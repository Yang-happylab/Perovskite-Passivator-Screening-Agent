"""Read saved, current-model explanations without loading weights or computing SHAP."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from .feature_glossary import describe_feature

MAX_FILE_BYTES = 2 * 1024 * 1024
CAVEAT_ZH = '这是模型的整体解释，不是当前单个分子的贡献，也不能证明因果。排序靠前不代表数值越大越好。'
CAVEAT_EN = 'Global model context, not contributions for an individual molecule or proof of causality. A high rank does not mean a larger descriptor value is better.'


def _read(path, root, evidence):
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Explanation file outside the selected model')
    before = path.stat()
    if before.st_size > MAX_FILE_BYTES:
        raise ValueError('Explanation file exceeds the display limit')
    data = path.read_bytes()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Explanation files changed during loading; refresh after training finishes')
    evidence.append((path, after.st_size, after.st_mtime_ns, hashlib.sha256(data).hexdigest()))
    return data.decode('utf-8-sig')


def _ranking(text, value_key):
    reader = csv.DictReader(io.StringIO(text))
    if not {'feature', value_key}.issubset(reader.fieldnames or []):
        raise ValueError('Explanation table has missing columns')
    rows, seen = [], set()
    for row in reader:
        name = row['feature'].strip()
        value = float(row[value_key])
        if not name or len(name) > 200 or name in seen or not math.isfinite(value) or value < 0:
            raise ValueError('Explanation table has invalid or duplicate feature values')
        seen.add(name)
        rows.append({'feature': name, 'importance': value})
        if len(rows) > 5000:
            raise ValueError('Too many explanation features')
    if not rows or sum(row['importance'] for row in rows) <= 0:
        raise ValueError('Explanation table contains no usable importance values')
    return sorted(rows, key=lambda row: (-row['importance'], row['feature']))


def load_interpretation(*, resolver=None):
    if resolver is None:
        from ...model_contracts import resolve_predictive_model_dir
        resolver = resolve_predictive_model_dir
    directory, _ = resolver('latest')
    directory = Path(directory).resolve()
    evidence = []
    manifest = json.loads(_read(directory / 'model_manifest.json', directory, evidence))
    if not isinstance(manifest, dict):
        raise ValueError('Invalid model manifest')
    output = {'model_version': directory.name, 'scope': 'global', 'targets': [],
              'caveat_zh': CAVEAT_ZH, 'caveat_en': CAVEAT_EN}
    base = directory / 'diagnostics' / '06_explainability'
    for key, label in (('strength', 'Strength'), ('stability', 'Stability')):
        target = {'key': key, 'label': label, 'projected': [], 'model_importance': []}
        try:
            meta = json.loads(_read(base / f'{key}_shap_metadata.json', directory, evidence))
            if not isinstance(meta, dict) or any(
                not isinstance(meta.get(field), str) or len(meta[field]) > 200
                for field in ('method', 'model_type', 'input_space')
            ):
                raise ValueError('Invalid explanation metadata')
            for field in ('background_count', 'nsamples'):
                value = meta.get(field)
                if value is not None and (type(value) is not int or not 0 <= value <= 1000000):
                    raise ValueError('Invalid explanation sample count')
            if meta.get('affine_calibration_included') is not None and type(meta['affine_calibration_included']) is not bool:
                raise ValueError('Invalid calibration metadata')
            if meta.get('method') != 'KernelSHAP_final_predictor' or meta.get('input_space') != 'saved_pca_scores':
                raise ValueError('Unsupported saved explanation method')
            model_type = meta.get('model_type')
            weighted = model_type in {'ridge', 'lgbm', 'lgbm_ridge_blend'}
            basis_zh = ('绝对 PCA 载荷乘以模型分量权重，属于近似排序，不是原始特征 SHAP。' if weighted else
                        '现有文件按 PCA 方差权重投影，描述结构差异，不代表对该性能的预测贡献。')
            basis_en = ('Absolute PCA loadings weighted by model component weights: an approximate ranking, not raw-feature SHAP.' if weighted else
                        'Saved projection uses PCA variance weights: structural variation, not predictive contributions to this target.')
            target.update(
                projected_title_zh='原始特征近似重要性' if weighted else '原始特征结构分布参考',
                projected_title_en='Approximate original-feature importance' if weighted else 'Original-feature variation reference',
                projected_note_zh=basis_zh, projected_note_en=basis_en,
                metadata={**{key: meta.get(key) for key in ('method', 'model_type', 'input_space', 'background_count', 'nsamples', 'affine_calibration_included')},
                          'model_contract': manifest.get('model_contract'),
                          'feature_contract': manifest.get('feature_contract'),
                          'projection_kind': 'model_weighted' if weighted else 'variance_proxy',
                          'projection_method': 'PCA_projection',
                          'projection_basis_zh': basis_zh, 'projection_basis_en': basis_en})
            for field, filename, value_key in (
                ('model_importance', f'{key}_shap_summary.csv', 'mean_abs_shap'),
                ('projected', f'{key}_pca_projected_importance.csv', 'importance'),
            ):
                try:
                    text = _read(base / filename, directory, evidence)
                    if field == 'projected' and any(row.get('method') != 'PCA_projection' for row in csv.DictReader(io.StringIO(text))):
                        raise ValueError('Unsupported original-feature projection')
                    rows = _ranking(text, value_key)
                    target[field] = ([{**row, 'explanation': describe_feature(row['feature'])} for row in rows]
                                     if field == 'projected' else rows)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    target[field + '_error'] = 'Saved ranking unavailable: ' + type(exc).__name__
            if not target['projected'] and not target['model_importance']:
                target['error'] = 'No saved rankings available for this target'
        except (OSError, ValueError, KeyError, TypeError) as exc:
            target['error'] = 'Saved explanation unavailable for this model: ' + type(exc).__name__
        output['targets'].append(target)
    output['components'] = {}
    try:
        rows = csv.DictReader(io.StringIO(_read(directory / 'diagnostics' / '03_dimensionality_reduction' / 'pca_component_loadings.csv', directory, evidence)))
        seen = set()
        for row in rows:
            component, feature = row['component'], row['feature']
            loading = float(row['loading'])
            if not component.startswith('PC') or not component[2:].isdigit() or not feature or len(feature) > 200 or not math.isfinite(loading) or (component, feature) in seen:
                raise ValueError('Invalid component loading')
            seen.add((component, feature))
            if len(seen) > 50000:
                raise ValueError('Too many component loadings')
            output['components'].setdefault(component, []).append({'feature': feature, 'loading': loading})
        for rows in output['components'].values():
            rows.sort(key=lambda row: (-abs(row['loading']), row['feature']))
    except (OSError, ValueError, KeyError, TypeError):
        output['components'] = {}
        output['components_error'] = 'Saved component loadings unavailable'
    # Reject a mixed snapshot if any earlier file changed while another was read.
    for path, size, mtime, _ in evidence:
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
            raise ValueError('Explanation files changed; refresh after training finishes')
    output['snapshot_id'] = hashlib.sha256(json.dumps(
        [(str(path.relative_to(directory)), digest) for path, _, _, digest in evidence],
        separators=(',', ':')).encode()).hexdigest()
    return output


def interpretation_packet(data):
    """Small, explicit share payload; never includes paths, weights or molecular rows."""
    targets = []
    for target in data['targets']:
        if target.get('error'):
            continue
        targets.append({key: target[key] for key in ('key', 'label', 'metadata')} | {
            'projected': target['projected'][:15],
            'projected_total_features': len(target['projected']),
            'model_importance': target['model_importance'][:15],
            'model_total_features': len(target['model_importance']),
            'projected_error': target.get('projected_error'),
            'model_importance_error': target.get('model_importance_error'),
        })
    if not targets:
        raise ValueError('No saved explanations are available to share')
    return {'schema': 'global_interpretation_v1', 'model_version': data['model_version'],
            'snapshot_id': data['snapshot_id'], 'scope': 'global', 'selection': 'top_15_per_ranking',
            'caveat_zh': CAVEAT_ZH, 'caveat_en': CAVEAT_EN, 'targets': targets}
