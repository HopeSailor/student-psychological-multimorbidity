"""Apply one recorded UK model to the pilot, with no tuning or refitting."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from predict import predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOMAINS = ['depression', 'anxiety', 'suicide_indicator_as_administered']
LABELS = ['depression_risk', 'anxiety_risk', 'suicidal_behavior_risk']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(k, n):
    if not n:
        return [None, None]
    p = k / n; z = 1.959963984540054
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    width = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [float(center-width), float(center+width)]


def decision(y, flag):
    y = y.astype(bool); flag = flag.astype(bool)
    tp, tn = int((y & flag).sum()), int((~y & ~flag).sum())
    fn, fp = int((y & ~flag).sum()), int((~y & flag).sum())
    r = {'n': len(y), 'positive': int(y.sum()), 'reviewed': int(flag.sum()),
         'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp}
    for key, k, n in [('sensitivity', tp, tp+fn), ('specificity', tn, tn+fp),
                      ('ppv', tp, tp+fp), ('npv', tn, tn+fn), ('review_proportion', int(flag.sum()), len(y))]:
        r[key] = k/n if n else None
        r[key+'_ci'] = wilson(k, n)
    return r


def calibration(y, p):
    z = logit(np.clip(p, 1e-6, 1-1e-6))
    x = np.column_stack([np.ones(len(z)), z])
    def objective(b):
        f = x@b
        return float(np.mean(np.logaddexp(0, f)-y*f)), x.T@(expit(f)-y)/len(y)
    fitted = minimize(objective, [0., 1.], jac=True, method='BFGS', options={'gtol': 1e-8})
    if not fitted.success and np.abs(fitted.jac).max() > 1e-6:
        raise RuntimeError('Calibration diagnostic did not converge')
    return {'intercept': float(fitted.x[0]), 'slope': float(fitted.x[1]),
            'mean_predicted': float(p.mean()), 'observed_prevalence': float(y.mean())}


def discrimination(y, p, draws):
    estimates = [roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p)]
    boot = []
    for idx in draws:
        if np.unique(y[idx]).size == 2:
            boot.append([roc_auc_score(y[idx], p[idx]), average_precision_score(y[idx], p[idx]),
                         brier_score_loss(y[idx], p[idx])])
    intervals = np.quantile(boot, [.025, .975], axis=0)
    r = {'bootstrap_valid': len(boot)}
    for i, name in enumerate(['auroc', 'auprc', 'brier']):
        r[name] = float(estimates[i]); r[name+'_ci'] = intervals[:, i].tolist()
    r['calibration'] = calibration(y, p)
    return r


def main():
    out = HERE / 'outputs'
    if out.exists():
        raise FileExistsError('Results already exist; no unrecorded reruns.')
    selected = json.loads((HERE/'model/selection.json').read_text())
    assert digest(HERE/'model/model.json') == selected['portable_sha256']
    assert digest(HERE/'protocol.json') == selected['protocol_sha256']
    assert digest(ROOT/selected['source_artifact']) == selected['source_sha256']
    model = json.loads((HERE/'model/model.json').read_text())
    data = pd.read_csv(HERE/'restricted/pilot.csv')
    y = data[LABELS].to_numpy(int); any_y = y.max(axis=1)
    pred = predict(data, model)
    np.testing.assert_allclose(pred['profiles'].sum(axis=1), 1, atol=1e-12)
    assert np.isfinite(pred['probability']).all() and len(data) == 270
    draws = np.random.default_rng(20261203).integers(0, len(y), size=(2000, len(y)))
    primary = pred['score'] >= model['thresholds']['cal95']
    secondary = pred['score'] >= model['thresholds']['cal99']
    result = {'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'selection': selected, 'n': len(data), 'any_positive': int(any_y.sum()),
        'questions': model['columns'], 'primary_threshold_raw': model['thresholds']['cal95'],
        'primary': {**decision(any_y, primary), **discrimination(any_y, pred['probability'], draws)},
        'secondary99': decision(any_y, secondary), 'domains': {},
        'raw_composite_brier': float(brier_score_loss(any_y, pred['score'])),
        'protocol': json.loads((HERE/'protocol.json').read_text()),
        'source_hashes': {p.name: digest(p) for p in [HERE/'score.py', HERE/'predict.py', HERE/'evaluate.py',
            HERE/'restricted/pilot.csv', HERE/'model/item_mapping.csv']}}
    output = pd.DataFrame({'source_index': data.source_index, 'any_positive': any_y,
        'score': pred['score'], 'probability': pred['probability'],
        'review95': primary.astype(int), 'review99': secondary.astype(int)})
    rows = [{'outcome': 'any_positive', **{k:v for k,v in result['primary'].items() if not isinstance(v, (dict, list))}}]
    for j, name in enumerate(DOMAINS):
        p = pred['marginals'][:, j]; threshold = model['label_cut'][j]
        d = {**decision(y[:, j], p >= threshold), **discrimination(y[:, j], p, draws),
             'threshold': threshold, 'unified_review95': decision(y[:, j], primary)}
        result['domains'][name] = d
        output[LABELS[j]] = y[:, j]; output['p_'+name] = p
        output['label_'+name] = (p >= threshold).astype(int)
        rows.append({'outcome': name, **{k:v for k,v in d.items() if not isinstance(v, (dict, list))}})
    only = (y[:, 2] == 1) & (y[:, :2].sum(axis=1) == 0)
    result['suicide_only'] = {'positive': int(only.sum()), 'captured95': int((only & primary).sum()),
                              'missed95': int((only & ~primary).sum())}
    # Cross-check the composite decision and monotone calibration ordering.
    a,b = model['calibrator']; cut = expit(a+b*logit(model['thresholds']['cal95']))
    assert np.array_equal(primary, pred['probability'] >= cut)
    assert np.all(primary <= secondary)
    out.mkdir()
    output.to_csv(HERE/'restricted/predictions.csv', index=False)
    (out/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    print('Primary composite:', json.dumps(result['primary'], indent=2))
    print('Secondary 99%:', json.dumps(result['secondary99'], indent=2))
    for name,d in result['domains'].items():
        print(name, json.dumps({'auroc':d['auroc'], 'label_sensitivity':d['sensitivity'],
            'label_fn':d['fn'], 'review_capture':d['unified_review95']['sensitivity'],
            'review_fn':d['unified_review95']['fn']}))
    print('Suicide-only:', result['suicide_only'])


if __name__ == '__main__':
    main()
