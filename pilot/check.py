"""Independent replay of the unchanged original artifact and reported counts."""
import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'uk/benchmark'), str(ROOT/'uk')]

def main():
    selection = json.loads((HERE/'model/selection.json').read_text())
    result = json.loads((HERE/'outputs/results.json').read_text())
    hashes = {**selection['source_code_sha256'], selection['source_artifact']: selection['source_sha256'],
              'pilot/model/model.json': selection['portable_sha256'],
              'pilot/protocol.json': selection['protocol_sha256']}
    for name, expected in hashes.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    saved = joblib.load(ROOT/selection['source_artifact'])
    data = pd.read_csv(HERE/'restricted/pilot.csv')
    reported = pd.read_csv(HERE/'restricted/predictions.csv')
    score, margins, profiles = saved['model'].predict(saved['features'].transform(data))
    np.testing.assert_allclose(score, reported.score, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(saved['calibrator'].predict(score), reported.probability, atol=1e-12, rtol=1e-12)
    names = ['depression','anxiety','suicide_indicator_as_administered']
    np.testing.assert_allclose(margins, reported[['p_'+s for s in names]], atol=1e-12, rtol=1e-12)
    y = data[['depression_risk','anxiety_risk','suicidal_behavior_risk']].max(axis=1).to_numpy(bool)
    npos, nneg = y.sum(), (~y).sum()
    auc = (rankdata(score)[y].sum()-npos*(npos+1)/2)/(npos*nneg)
    np.testing.assert_allclose(auc, result['primary']['auroc'], atol=1e-12)
    counts = {}
    for policy, key in [('cal95','primary'), ('cal99','secondary99')]:
        flag = score >= saved['thresholds'][policy]
        c = {'reviewed': int(flag.sum()), 'tp': int((flag & y).sum()),
             'fn': int((~flag & y).sum()), 'fp': int((flag & ~y).sum()), 'tn': int((~flag & ~y).sum())}
        assert all(result[key][k] == v for k,v in c.items())
        counts[policy] = c
    audit = {'passed': True, 'records': len(data), 'tolerance': 1e-12,
             'original_model_replay': True, 'rank_sum_auc': float(auc),
             'hashes_checked': len(hashes), 'counts': counts}
    (HERE/'outputs/check.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit, indent=2))

if __name__ == '__main__':
    main()
