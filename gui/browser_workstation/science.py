"""One persistent, spawned scientific process, separate from HTTP threads."""
import multiprocessing
import re


def cuda_status():
    try:
        import torch
        if not torch.cuda.is_available():
            return {'available': False, 'reason': 'cuda_unavailable'}
        probe = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()
        del probe
        return {'available': True, 'reason': 'ready'}
    except ImportError:
        return {'available': False, 'reason': 'torch_missing'}
    except Exception:
        return {'available': False, 'reason': 'cuda_initialization_failed'}


def _serve(connection):
    service = None
    while True:
        request = connection.recv()
        if request is None:
            break
        operation, payload = request
        try:
            if operation == 'cuda_status':
                result = cuda_status()
            elif operation == 'predict':
                from ...unimol2_predictor.fast_prediction import FastPredictionService
                if service is None:
                    service = FastPredictionService()
                result = service.predict_auto(payload['smiles'], strategy='robust', timeout_seconds=60.0)
            elif operation == 'explore_generate':
                from ...generation.user_exploration import generate_random_exploration_candidates
                result = generate_random_exploration_candidates()
            elif operation == 'basic_pipeline':
                from ...paths import output_path
                from .molecular_pipeline import run_basic_pipeline
                task_id = payload['task_id']
                if not re.fullmatch(r'[a-f0-9]{24}', task_id):
                    raise ValueError('Invalid molecular task ID')
                result = run_basic_pipeline(
                    payload, output_path(f'quantum/workstation/{task_id}'),
                    lambda phase: connection.send(('progress', phase)),
                )
            elif operation == 'enrich':
                from ...generation.user_exploration import ExplorationIdentity, enrich_user_exploration, _exploration_sandbox
                from ...unimol2_predictor.fast_prediction import FastPredictionService
                identity = ExplorationIdentity(**payload)
                def progress(phase):
                    connection.send(('progress', phase))
                progress('cache_check')
                result = enrich_user_exploration(identity, confirmed=True, promote=False, stage_callback=progress)
                if result['failed'] or result['tombstoned']:
                    raise RuntimeError('Sandbox quantum calculation failed or has a failure tombstone; inspect Professional view. No formal data was written.')
                # Preserve a completed calculation even when model inference fails.
                try:
                    progress('final_prediction')
                    if service is None:
                        service = FastPredictionService()
                    result['prediction'] = service.predict_sandbox(identity.canonical_smiles, _exploration_sandbox())
                except Exception as exc:
                    result['prediction_error'] = f'{type(exc).__name__}: {exc}'
            else:
                raise ValueError('Unknown scientific operation')
            connection.send((True, result))
        except Exception as exc:
            connection.send((False, f'{type(exc).__name__}: {exc}'))
    connection.close()


class ScienceProcess:
    def __init__(self):
        self.process = None
        self.connection = None

    def run(self, operation, payload, progress_callback=None):
        if self.process is None or not self.process.is_alive():
            context = multiprocessing.get_context('spawn')
            self.connection, child = context.Pipe()
            self.process = context.Process(target=_serve, args=(child,), daemon=False)
            self.process.start()
            child.close()
        self.connection.send((operation, payload))
        while True:
            while not self.connection.poll(0.25):
                if not self.process.is_alive():
                    raise RuntimeError('Scientific worker exited; no result was returned')
            success, result = self.connection.recv()
            if success == 'progress':
                if progress_callback:
                    progress_callback(result)
                continue
            break
        if not success:
            raise RuntimeError(result)
        return result

    def close(self):
        if self.process is not None and self.process.is_alive():
            self.connection.send(None)
            self.process.join()
        if self.connection is not None:
            self.connection.close()
