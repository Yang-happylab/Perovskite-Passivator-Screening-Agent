"""Local-only identity of a validation copy; never supplied by an API caller."""
import json
from ...paths import PROJECT_ROOT


def workspace_scope():
    marker = PROJECT_ROOT / '.validation_workspace.json'
    if not marker.exists():
        return 'formal'
    data = json.loads(marker.read_text(encoding='utf-8'))
    if data.get('scope') not in {'test', 'protected'}:
        raise ValueError('Invalid validation workspace marker')
    return data['scope']


def require_promotion_allowed():
    scope = workspace_scope()
    if scope == 'protected':
        raise PermissionError('Baseline source is protected. Use the independent test workspace for promotion.')
    return scope
