"""Validated single-molecule goals and local authorization from chat."""

import math
import re
import secrets
from dataclasses import asdict

WORKFLOWS = frozenset(('fast', 'sandbox', 'fast_then_sandbox', 'basic'))
APPROVAL = re.compile(
    r'(?:可以|同意|确认|好|好的|行|开始(?:吧)?|执行(?:吧)?|继续(?:吧)?|'
    r'可以[,， ]*(?:开始|执行|继续|开算)(?:吧)?|yes|ok(?:ay)?|approved|(?:yes[, ]+)?(?:go ahead|start|proceed))',
    re.IGNORECASE,
)
CANCEL = re.compile(
    r'取消(?:任务|计算)?|先别算|别算了|先不算|(?:先)?不要(?:算|执行|运行)|cancel|stop|do not run',
    re.IGNORECASE,
)


def short_answer(message):
    return message.strip().rstrip('。！!，, .')


def directly_requested(message, workflow):
    # A model proposal alone cannot grant execution. Quoted examples do not
    # provide local authorization, and an unrecognized condition needs review.
    command = re.sub(r'“[^”]*”|"[^"]*"|‘[^’]*’', '', message.lower())
    if re.search(r'(?:不要|不用|先别)(?:再|急着)?(?:跑|算|运行|计算|执行|做|复核|预测)|'
                 r'不运行|不执行|不做|不算|暂缓|先讨论|先给.{0,8}方案|'
                 r'怎么|如何|示例|假设|例子|仅.*单点|只.*单点|先输出.*输入|'
                 r"\b(?:not|never|without|example|hypothetically|how to|how (?:do|would)|only.*single[- ]point)\b",
                 command):
        return False
    if not re.search(r'跑|算|快筛|评估|预测|复核|执行|开始|'
                     r'\b(?:run|start|perform|assess|evaluate|predict|screen|calculate|compute)\b', command):
        return False
    conditional = bool(re.search(r'如果|满足|达标|若|\b(?:if|provided that|only when)\b', command))
    sandbox = bool(re.search(r'隔离箱|复核|multiwfn|\bsandbox\b', command))
    if workflow == 'fast_then_sandbox':
        criteria = re.sub(r'\[[^\]]+\]', '', command)
        return bool(conditional and sandbox and re.search(r'(?<![a-z])ref(?![a-z])', criteria)
                    and re.search(r'两项.{0,12}(?:都|均)|\bboth\b', command)
                    and re.search(r'好|优于|超过|高于|\b(?:beat|above|exceed|better)\b', command)
                    and not re.search(r'\d|%|标准差|置信|区间|风险|\b(?:sigma|interval|risk)\b', criteria))
    if conditional:
        return False
    if workflow == 'basic':
        return bool(re.search(r'基本流水线|基础流水线|\bbasic (?:molecular )?pipeline\b', command)
                    or all(program in command for program in ('xtb', 'crest', 'gaussian')))
    if workflow == 'sandbox':
        return sandbox and not re.search(r'gaussian|crest|流水线', command)
    return not (sandbox or re.search(r'gaussian|crest|流水线|\b(?:pipeline|xtb)\b', command))


def plan_goal(work, proposed, payload, message, sequence):
    if set(proposed) != {'workflow', 'smiles', 'execute'}:
        raise ValueError('Invalid molecular goal fields')
    workflow = proposed['workflow']
    if not isinstance(workflow, str) or workflow not in WORKFLOWS or type(proposed['execute']) is not bool:
        raise ValueError('Unsupported molecular goal')
    smiles = proposed['smiles']
    if smiles is None:
        smiles = payload.get('selected_smiles', '')
    else:
        smiles_chars = r'A-Za-z0-9_@+\-\[\]().#=/\\%'
        if (not isinstance(smiles, str) or not 0 < len(smiles) <= 10000
                or not re.search(rf'(?<![{smiles_chars}]){re.escape(smiles)}(?![{smiles_chars}])', message)):
            raise ValueError('Use the selected molecule or paste its exact SMILES in this message')
    if not isinstance(smiles, str) or not 0 < len(smiles.strip()) <= 10000:
        raise ValueError('Select a molecule or paste its SMILES in chat')
    identity = work._identity(smiles.strip())
    from rdkit import Chem
    original = Chem.MolFromSmiles(smiles.strip())
    unchanged_charge = original is not None and Chem.GetFormalCharge(original) == 1
    execute = proposed['execute'] and unchanged_charge and directly_requested(message, workflow)
    goal = {
        'id': secrets.token_hex(12), 'workflow': workflow, 'molecule': asdict(identity),
        'requested_message': sequence, 'request_id': payload.get('request_id'),
        'status': 'awaiting_approval',
    }
    return run_goal(work, goal, sequence, payload.get('request_id')) if execute else work._save_goal(goal)


def handle_pending(work, payload, message):
    goal = work.goal
    if not goal:
        return None
    request_id = payload.get('request_id')
    if request_id and request_id in {goal.get('request_id'), goal.get('approved_request_id')}:
        return goal
    if goal['status'] != 'awaiting_approval':
        return None
    answer = short_answer(message)
    if not (APPROVAL.fullmatch(answer) or CANCEL.fullmatch(answer)):
        return None
    if payload.get('goal_id') != goal['id']:
        raise PermissionError('The current task has changed. Review its details before replying.')
    sequence = work.history.append_message(work.session_id, 'user', message)
    work.pending = work.ticket = None
    if CANCEL.fullmatch(answer):
        return work._save_goal({**goal, 'status': 'cancelled', 'approved_request_id': request_id})
    return run_goal(work, goal, sequence, request_id)


def prediction_receipt(result, result_id, mol_id):
    if (result.get('input') or {}).get('mol_id') != mol_id:
        raise ValueError('Prediction identity differs from the requested molecule')
    values = {}
    predictions = result['predictions']
    for target in ('Strength', 'Stability_AUC'):
        mean = float(predictions[target]['mean'])
        sigma = float(predictions[target]['sigma'])
        if not math.isfinite(mean) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError('Prediction contains invalid numerical values')
        values[target] = {'mean': mean, 'sigma': sigma}
    return {
        **values, 'result_id': result_id, 'route': result['route'],
        'ad_risk': predictions.get('applicability_domain', {}).get('risk_level'),
        'stability_definition': result.get('stability_definition', 'vs_ref'),
    }


def run_goal(work, goal, approval_sequence, request_id):
    goal = {
        **goal, 'status': 'running', 'approved_message': approval_sequence,
        'approved_request_id': request_id, 'results': {},
    }
    work._save_goal(goal)
    identity = goal['molecule']
    smiles = identity['canonical_smiles']
    workflow = goal['workflow']

    def progress(phase):
        goal['phase'] = phase
        work._save_goal(goal)

    try:
        if workflow in {'fast', 'fast_then_sandbox'}:
            progress('fast_prediction')
            prediction = work.dispatch('predict', {'smiles': smiles})
            fast = prediction_receipt(prediction, work.result_id, identity['mol_id'])
            goal['results']['fast'] = fast
            if workflow == 'fast_then_sandbox':
                if fast['stability_definition'] != 'vs_ref':
                    raise ValueError('REF-relative stability is unavailable for this prediction')
                goal['condition_met'] = fast['Strength']['mean'] > 0 and fast['Stability_AUC']['mean'] > 1
        if workflow == 'sandbox' or goal.get('condition_met'):
            progress('cache_check')
            plan = work.dispatch('enrich_plan', {'smiles': smiles})
            enriched = work.dispatch('enrich', {'confirmation_id': plan['confirmation_id'], 'confirmed': True})
            goal['results']['sandbox_quantum'] = True
            if enriched.get('prediction_error'):
                goal['error'] = str(enriched['prediction_error'])[:1000]
            else:
                goal['results']['sandbox'] = prediction_receipt(enriched['prediction'], work.result_id, identity['mol_id'])
        if workflow == 'basic':
            progress('preparing_geometry')
            result = work.science.run('basic_pipeline', {'task_id': goal['id'], **identity}, progress_callback=progress)
            goal['results']['basic'] = result
            if result.get('status') != 'complete':
                goal['error'] = str(result.get('error') or 'Molecular pipeline did not complete')[:1000]
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        goal['error'] = str(exc)[:1000]
    basic = goal['results'].get('basic', {})
    have_results = any(key in goal['results'] for key in ('fast', 'sandbox_quantum')) or basic.get('completed')
    goal['status'] = ('partial' if have_results else 'failed') if goal.get('error') else 'complete'
    return work._save_goal(goal)
