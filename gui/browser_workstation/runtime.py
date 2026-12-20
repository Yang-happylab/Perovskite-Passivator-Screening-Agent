"""Shared local state and explicit browser operations. No arbitrary executor."""
from dataclasses import asdict, replace
import copy
import json
import os
import secrets
import threading
import time
from urllib.parse import urlsplit

from ..harness_backend.agent_runtime import (
    GOAL_MODEL, AgentHistoryStore, OpenAICompatibleClient, load_agent_api_settings, load_api_key,
    save_api_key, load_saved_api_key,
    build_history_context, compact_conversation, make_result_packet,
)
from ..harness_backend.action_registry import ACTION_REGISTRY, issue_execution_ticket
from ..harness_backend.harness_gateway import execute_read_only_action, active_project_writer_processes
from ...generation.user_exploration import UserExplorationStore, formal_enrichment_plan
from ...paths import FIXED_QUANTUM
from .science import ScienceProcess
from .goals import handle_pending, plan_goal
from .prompts import browser_system_prompt, molecular_goal_contract
from .workspace_scope import workspace_scope, require_promotion_allowed


def confirmed(payload):
    if payload.get('confirmed') is not True:
        raise PermissionError('Explicit local confirmation required')


def text_field(payload, key, maximum=20000):
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f'Invalid {key}')
    return value.strip()


class Workstation:
    def __init__(self, history=None, exploration=None):
        self.history = history or AgentHistoryStore()
        self.exploration = exploration or UserExplorationStore()
        self.settings = load_agent_api_settings()
        self._lease = self.history.path.with_name('browser_workstation.lock').open('a+b')
        try:
            if os.name == 'posix':
                import fcntl
                fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                if self._lease.seek(0, 2) == 0:
                    self._lease.write(b'0')
                    self._lease.flush()
                self._lease.seek(0)
                msvcrt.locking(self._lease.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self._lease.close()
            raise RuntimeError('A browser workstation is already running for this project') from None
        self.key = None
        self.original_endpoint = self.settings.base_url
        self.lock = threading.RLock()
        self.thread = None
        self.science = ScienceProcess()
        self.generation_environment = None
        self.job = None
        self.pending = None
        self.ticket = None
        self.execution = None
        self.validation = None
        self.candidates = []
        self.exploration_batch = []
        self.interpretation = None
        self.previews = {}
        self.confirmations = {}
        self.session_id = self.history.open_session()
        self.history.cleanup_expired(exclude_session_id=self.session_id)
        self.result_id = None
        self.result = None
        self._restore_result()

    def _restore_result(self):
        item = self.history.latest_result(self.session_id)
        self.result_id, self.result = item if item else (None, None)
        self.goal = self.history.latest_goal(self.session_id)
        if self.goal and self.goal['status'] == 'running':
            self._save_goal({**self.goal, 'status': 'interrupted'})

    def _save_goal(self, goal):
        with self.lock:
            self.history.save_goal(self.session_id, goal)
            self.goal = copy.deepcopy(goal)
            return self.goal

    def key_present(self):
        try:
            return bool(self._key())
        except Exception:
            return False

    def _key(self):
        if self.key:
            return self.key
        if self.settings.base_url == self.original_endpoint:
            return load_api_key(self.settings)
        return load_saved_api_key(self.settings)

    def state(self):
        with self.lock:
            result_in_library = None
            identity = (self.result or {}).get('input') or {}
            canonical = identity.get('canonical_cation_smiles') or identity.get('canonical_smiles') or identity.get('smiles')
            if canonical:
                from ...generation.quantum_cache import SharedQuantumCache
                try:
                    result_in_library = SharedQuantumCache().lookup(canonical) is not None
                except Exception:
                    pass  # Unknown membership must not enable a promotion button.
            messages = self.history.load_display_messages(self.session_id)
            for message in messages:
                message['content'] = message['content'].split('\n\nAPPROVED_EXECUTION_PACKET:')[0].split('\n\nAPPROVED_RESULT_PACKET:')[0].split('\n\nAPPROVED_INTERPRETATION_PACKET:')[0]
            return copy.deepcopy({
                'session_id': self.session_id, 'sessions': self.history.list_sessions(),
                'workspace_scope': workspace_scope(),
                'fixed_quantum': FIXED_QUANTUM,
                'result_in_library': result_in_library,
                'messages': messages, 'result': self.result, 'pending': self.pending,
                'goal': self.goal,
                'job': self.job, 'busy': self.thread is not None and self.thread.is_alive(),
                'settings': {'base_url': self.settings.base_url, 'model': self.settings.model, 'key_present': self.key_present()},
                'exploration': self.exploration.list_records(), 'candidates': self.candidates,
                'generation_environment': self.generation_environment,
                'exploration_batch': self.exploration_batch,
                'validation': self.validation, 'execution_available': self.execution is not None,
                'capabilities': [{'action_id': key, 'title': spec.title, 'reason': spec.reason,
                                  'arguments': {'preflight_only': True, 'model_dir': 'latest'} if key == 'run_pipeline' else {}}
                                 for key, spec in ACTION_REGISTRY.items()],
            })

    def start(self, operation, payload):
        allowed = {'session_new', 'session_select', 'session_delete', 'configure', 'models',
                   'chat', 'propose', 'execute', 'validate', 'predict', 'explore_generate',
                   'explore_select', 'explore_delete', 'explore_result', 'enrich_plan', 'enrich', 'promote_plan', 'promote',
                   'landscape', 'artifacts', 'interpretation', 'viewer', 'repair_tag', 'lookup_cas', 'check_generation_environment', 'sandbox_list'}
        if operation not in allowed:
            raise ValueError('Unknown operation')
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError('A task is active. Wait for completion before changing the workspace.')
            job_id = secrets.token_hex(12)
            self.job = {'id': job_id, 'operation': operation, 'status': 'running', 'error': '', 'result': None}
            self.thread = threading.Thread(target=self._run, args=(operation, copy.deepcopy(payload)), daemon=False)
            self.thread.start()
            return {'job_id': job_id}

    def _run(self, operation, payload):
        started = time.monotonic()
        try:
            result = self.dispatch(operation, payload)
            with self.lock:
                self.job.update(status='complete', result=result, elapsed_seconds=round(time.monotonic()-started, 1))
        except Exception as exc:
            # Never include credentials in UI/history/logs, including provider errors.
            message = f'{type(exc).__name__}: {exc}'
            for secret in (self.key, payload.get('api_key')):
                if secret:
                    message = message.replace(secret, '[REDACTED]')
            with self.lock:
                self.job.update(status='failed', error=message[:4000])

    def _identity(self, smiles):
        from ...generation.structure_validator import validate_candidate_smiles
        result = validate_candidate_smiles(smiles, source='browser_workstation')
        if result.status not in {'accepted', 'repaired'}:
            raise ValueError(result.reason or result.rule)
        identity = self.exploration.identity_from_validation(result)
        self.validation = asdict(identity)
        return identity

    def _client(self):
        if not self.key_present():
            raise ValueError('API_KEY_REQUIRED')
        return OpenAICompatibleClient(self.settings, api_key=self._key())

    def _proposal(self, proposal, source):
        validation, ticket = issue_execution_ticket(proposal, source=source)
        self.ticket = ticket
        self.pending = None if validation.code == 'no_action' else {
            **asdict(validation), 'reason': str(proposal.get('reason', '')),
            'ticket_id': ticket.ticket_id if ticket else None,
        }
        return self.pending

    def preview(self, kind):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError('Wait for the active task')
            if kind == 'result' and self.result_id:
                packet = make_result_packet(self.result_id, self.history.remote_result(self.result_id))
            elif kind == 'execution' and self.execution:
                packet = copy.deepcopy(self.execution)
            elif kind == 'interpretation' and self.interpretation:
                from .interpretation import interpretation_packet
                packet = interpretation_packet(copy.deepcopy(self.interpretation))
            else:
                raise ValueError('No result available for this preview')
            identifier = secrets.token_hex(20)
            self.previews = {identifier: (self.session_id, kind, packet, time.monotonic())}
            return {'preview_id': identifier, 'kind': kind, 'payload': packet}

    def dispatch(self, operation, payload):
        if FIXED_QUANTUM and operation in {'promote_plan', 'promote'}:
            raise PermissionError('The fixed-geometry quantum library is read-only')
        if operation in {'enrich', 'promote', 'repair_tag'} and active_project_writer_processes():
            raise RuntimeError('A project writer is active; stop it before calculation, promotion or curation')
        if operation.startswith('session_'):
            if operation != 'session_new':
                identifier = text_field(payload, 'id', 100)
                if identifier not in {row['session_id'] for row in self.history.list_sessions()}:
                    raise ValueError('Unknown session')
            if operation == 'session_delete':
                confirmed(payload)
                self.history.delete_session(identifier)
                if identifier != self.session_id:
                    return {'deleted': identifier}
                self.session_id = self.history.open_session()
            elif operation == 'session_new':
                self.session_id = self.history.open_session(new=True)
            else:
                self.session_id = identifier
            self.pending = self.ticket = self.execution = self.validation = None
            self.previews.clear()
            self.confirmations.clear()
            self.candidates = []
            self.exploration_batch = []
            self._restore_result()
            return {'session_id': self.session_id}
        if operation == 'configure':
            base = text_field({'base_url': payload.get('base_url', self.settings.base_url)}, 'base_url', 2048).rstrip('/')
            parsed = urlsplit(base)
            if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError('Invalid provider endpoint')
            if parsed.scheme == 'http' and parsed.hostname not in {'localhost', '127.0.0.1', '::1'}:
                raise ValueError('Remote provider endpoints require HTTPS')
            key = payload.get('api_key', '')
            if not isinstance(key, str) or len(key) > 8192:
                raise ValueError('Invalid API key')
            endpoint_changed = base != self.settings.base_url
            if endpoint_changed:
                self.key = None
            self.settings = replace(self.settings, base_url=base, model=text_field(payload, 'model', 200),
                                    key_file=None if endpoint_changed else self.settings.key_file,
                                    request_options=None if endpoint_changed else self.settings.request_options)
            if key.strip():
                self.key = key.strip()
                if payload.get('save_key') is True:
                    save_api_key(self.settings, self.key)
            return {'saved': bool(key and payload.get('save_key')), 'key_present': self.key_present()}
        if operation == 'models':
            return {'models': self._client().list_models()}
        if operation == 'chat':
            content = text_field(payload, 'text')
            if payload.get('session_id', self.session_id) != self.session_id:
                raise PermissionError('The active conversation changed. Send the message again there.')
            for field in ('goal_id', 'request_id'):
                if field in payload and payload[field] is not None:
                    text_field(payload, field, 80)
            shares = [kind for kind in ('result', 'execution', 'interpretation') if payload.get('share_' + kind)]
            if len(shares) > 1:
                raise ValueError('Share exactly one evidence packet at a time')
            if not shares:
                goal = handle_pending(self, payload, content)
                if goal is not None:
                    return {'goal': goal}
            client = self._client()
            if shares:
                confirmed(payload)
                preview = self.previews.pop(payload.get('preview_id', ''), None)
                if not preview or preview[0] != self.session_id or time.monotonic() - preview[3] > 600:
                    raise PermissionError('Fresh result preview and confirmation required')
                kind = shares[0]
                if preview[1] != kind:
                    raise PermissionError('Preview kind mismatch')
                content += '\n\nAPPROVED_' + kind.upper() + '_PACKET:\n' + json.dumps(preview[2], ensure_ascii=False)
            sequence = self.history.append_message(self.session_id, 'user', content)
            try:
                compact_conversation(client, self.history, self.session_id)
            except Exception:
                pass
            system = browser_system_prompt(payload.get('language'))
            allows_goals = client.settings.model == GOAL_MODEL and not shares
            if allows_goals:
                system += molecular_goal_contract(bool(payload.get('selected_smiles')))
            messages = [{'role': 'system', 'content': system}] + build_history_context(self.history, self.session_id)
            response = client.complete_json(messages)
            fields = {'reply', 'proposed_action'}
            if allows_goals and 'goal' in response:
                fields.add('goal')
            if set(response) != fields or not isinstance(response['reply'], str) or not isinstance(response['proposed_action'], dict):
                raise ValueError('Invalid planner response schema; no action issued')
            if 'goal' in fields and (not isinstance(response['goal'], dict) or response['proposed_action'] != {
                'action_id': None, 'arguments': {}, 'reason': '',
            }):
                raise ValueError('A molecular goal requires a single calculation proposal')
            self.history.record_submission(self.session_id, self.result_id if payload.get('share_result') else None,
                                           client.settings.model, json.dumps(messages, ensure_ascii=False))
            self.history.append_message(self.session_id, 'assistant', response['reply'])
            self._proposal(response['proposed_action'], 'api')
            if 'goal' in fields:
                goal = plan_goal(self, response['goal'], payload, content, sequence)
                return {'reply': response['reply'], 'goal': goal}
            return {'reply': response['reply']}
        if operation == 'propose':
            return self._proposal({k: payload[k] for k in ('action_id', 'arguments', 'reason')}, 'button')
        if operation == 'execute':
            confirmed(payload)
            if self.ticket is None or payload.get('ticket_id') != self.ticket.ticket_id:
                raise PermissionError('No matching locally issued ticket')
            ticket, self.ticket = self.ticket, None
            self.pending = None
            execution = execute_read_only_action(ticket)
            self.execution = {key: getattr(execution, key) for key in ('action_id', 'terminal_status', 'exit_code', 'stdout', 'stderr')}
            self.execution['protected_state_unchanged'] = not bool(execution.changed_paths)
            return {**self.execution, 'analysis_pending': True}
        if operation == 'validate':
            return asdict(self._identity(text_field(payload, 'smiles', 10000)))
        if operation == 'predict':
            identity = self._identity(text_field(payload, 'smiles', 10000))
            result = self.science.run('predict', {'smiles': identity.canonical_smiles})
            self.result = result
            self.result_id = self.history.save_result(self.session_id, result)
            origin = next((row.get('origin') for row in self.candidates if row['mol_id'] == identity.mol_id), 'user_drawn')
            self.exploration.record_prediction(result, origin=origin)
            return result
        if operation == 'lookup_cas':
            confirmed(payload)
            from .pubchem_lookup import lookup
            return lookup(text_field(payload, 'smiles', 10000))
        if operation == 'check_generation_environment':
            self.generation_environment = self.science.run('cuda_status', {})
            return self.generation_environment
        if operation == 'explore_generate':
            self.exploration_batch = []
            self.generation_environment = self.science.run('cuda_status', {})
            if self.generation_environment.get('available') is not True:
                raise RuntimeError('Local LLM generation requires working PyTorch CUDA')
            self.candidates = self.science.run(operation, {})
            for index, candidate in enumerate(self.candidates):
                with self.lock:
                    if self.job:
                        self.job.update(phase='predict', progress_current=index+1, progress_total=len(self.candidates))
                entry = {'candidate': candidate}
                try:
                    identity = self._identity(candidate['canonical_smiles'])
                    candidate['mol_id'] = identity.mol_id
                    candidate['head_type'] = identity.head_type
                    self.exploration.record_identity(identity, origin=candidate.get('origin') or 'random_mollama')
                    result = self.science.run('predict', {'smiles': identity.canonical_smiles})
                    result_id = self.history.save_result(self.session_id, result)
                    self.exploration.record_prediction(result, origin=candidate.get('origin') or 'random_mollama')
                    entry.update(result=result, result_id=result_id)
                except Exception as error:
                    entry['error'] = f'{type(error).__name__}: {error}'[:1000]
                self.exploration_batch.append(entry)
            successful = next((entry for entry in self.exploration_batch if 'result' in entry), None)
            self.result = successful['result'] if successful else None
            self.result_id = successful['result_id'] if successful else None
            return {'batch': self.exploration_batch}
        if operation == 'explore_result':
            identifier = text_field(payload, 'mol_id', 100)
            entry = next((item for item in self.exploration_batch if item['candidate'].get('mol_id') == identifier and 'result' in item), None)
            if entry is None:
                raise ValueError('No successful result for this batch molecule')
            self.result, self.result_id = entry['result'], entry['result_id']
            return {'selected': identifier}
        if operation == 'explore_delete':
            confirmed(payload)
            identifier = text_field(payload, 'mol_id', 100)
            removed = self.exploration.delete_record(identifier)
            before = len(self.candidates)
            self.candidates = [row for row in self.candidates if row['mol_id'] != identifier]
            return {'mol_id': identifier, 'deleted': removed or len(self.candidates) < before}
        if operation == 'explore_select':
            identifier = text_field(payload, 'mol_id', 100)
            row = self.exploration.get_record(identifier) or next((row for row in self.candidates if row['mol_id'] == identifier), None)
            if row is None:
                raise ValueError('Unknown exploration identity')
            return asdict(self._identity(row['canonical_smiles']))
        if operation == 'sandbox_list':
            from ...generation.quantum_sandbox import QuantumSandbox
            from ...generation.user_exploration import DEFAULT_EXPLORATION_SANDBOX_ID
            sandbox = QuantumSandbox(DEFAULT_EXPLORATION_SANDBOX_ID)
            if sandbox.manifest is None:
                return {'records': []}
            records = sandbox.inspect()['records']
            for row in records:
                row['in_library'] = sandbox.formal_cache.lookup(row['canonical_smiles']) is not None
            return {'records': records}
        if operation in {'enrich_plan', 'promote_plan'}:
            identity = self._identity(text_field(payload, 'smiles', 10000))
            plan = formal_enrichment_plan(identity)
            target = 'enrich' if operation == 'enrich_plan' else 'promote'
            if target == 'promote':
                scope = require_promotion_allowed()
                from ...generation.user_exploration import _exploration_sandbox, _quantum_candidate
                sandbox = _exploration_sandbox()
                if sandbox.formal_cache.lookup(identity.canonical_smiles) is not None:
                    self.confirmations.clear()
                    return {'operation': target, 'already_in_library': True, 'identity': asdict(identity)}
                plan = sandbox.promote(_quantum_candidate(identity), execute=False)
                plan['destination_scope'] = scope
            identifier = secrets.token_hex(20)
            self.confirmations = {identifier: (target, identity, time.monotonic(), self.session_id)}
            return {'confirmation_id': identifier, 'operation': target, 'plan': plan, 'identity': asdict(identity)}
        if operation in {'enrich', 'promote'}:
            confirmed(payload)
            entry = self.confirmations.pop(payload.get('confirmation_id', ''), None)
            if not entry or entry[0] != operation or entry[3] != self.session_id or time.monotonic() - entry[2] > 600:
                raise PermissionError('Fresh calculation/promotion preview required')
            identity = entry[1]
            if operation == 'enrich':
                def progress(phase):
                    with self.lock:
                        if self.job:
                            self.job.update(phase=phase, phase_started_at=time.time())
                result = self.science.run('enrich', asdict(identity), progress_callback=progress)
                if result.get('prediction'):
                    self.result = result['prediction']
                    self.result_id = self.history.save_result(self.session_id, self.result)
                    self.exploration.record_prediction(self.result, origin='user_drawn')
                return result
            from ...generation.user_exploration import _exploration_sandbox, _quantum_candidate
            require_promotion_allowed()
            return _exploration_sandbox().promote(_quantum_candidate(identity), execute=True)
        if operation == 'interpretation':
            from .interpretation import load_interpretation
            self.interpretation = None
            self.previews = {key: item for key, item in self.previews.items() if item[1] != 'interpretation'}
            self.interpretation = load_interpretation()
            return copy.deepcopy(self.interpretation)
        if operation in {'landscape', 'artifacts'}:
            from ..harness_backend.prediction_landscape import latest_prediction_landscape
            landscape = latest_prediction_landscape()
            result = {'run': landscape.run_dir.name, 'completed_at': landscape.completed_at, 'candidate_rows': landscape.candidate_rows}
            if operation == 'landscape':
                result['points'] = [asdict(point) for point in landscape.points]
            result['files'] = [{'name': name, 'status': 'validated'} for name in (
                'candidate_predictions_raw.csv', 'candidate_recommendations.csv', 'candidate_recommendation_reserve.csv',
                'recommendation_selection_summary.json', 'run_manifest.json')]
            return result
        if operation in {'viewer', 'repair_tag'}:
            from .viewers import dispatch
            if operation == 'repair_tag':
                confirmed(payload)
                return dispatch('repair', {'op': 'tag', 'mol_id': payload.get('mol_id'), 'tag': payload.get('tag'), 'confirmed': True})
            kind = text_field(payload, 'kind', 80)
            started = time.monotonic()
            def progress(phase):
                with self.lock:
                    if self.job:
                        self.job.update(phase=phase, started_at=time.time()-(time.monotonic()-started))
            return dispatch(kind, {key: value for key, value in payload.items() if key != 'kind'}, progress=progress)
        raise ValueError('Unknown operation')

    def close(self):
        if self.thread:
            self.thread.join()
        self.science.close()
        self._lease.close()
