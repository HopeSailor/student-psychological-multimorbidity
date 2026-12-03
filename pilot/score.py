"""Reconstruct pilot item scores locally; never print individual responses."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

OUTCOMES = ['depression_risk', 'anxiety_risk', 'suicidal_behavior_risk']


def column(frame, prefix=None, number=None):
    found = [c for c in frame if str(c).startswith(prefix)] if prefix is not None else [
        c for c in frame if re.match(rf'^{number}[.．]', str(c))]
    if len(found) != 1:
        raise ValueError(f'Expected one column for {prefix or number}, got {len(found)}')
    return found[0]


def mapped(frame, col, mapping):
    value = frame[col].map(mapping)
    if value.isna().any():
        raise ValueError(f'Missing or unknown response code in {col}; no silent dropping')
    return value.astype(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Authorised local text-export workbook")
    source = parser.parse_args().input
    model = json.loads((HERE / 'model/model.json').read_text())
    if (HERE / 'restricted').exists():
        raise FileExistsError('Scored pilot already exists; preserve the audit trail.')
    raw = pd.read_excel(source)
    age = raw[column(raw, prefix='(1)A1')].astype(str).str.extract(r'(\d+)', expand=False).astype(float)
    eligible = age.ge(18) & raw[column(raw, prefix='A6')].eq('是') & raw[column(raw, prefix='A7')].eq('是')
    data = raw.loc[eligible]
    item = pd.DataFrame(index=data.index)
    mapping_rows = []
    pss = {'从不': 0, '几乎从不': 1, '有时': 2, '经常': 3, '非常经常': 4}
    ucla = {'从不': 1, '很少': 2, '有时': 3, '经常': 4}
    sci = {
        3: {'0–1晚': 4, '2晚': 3, '3晚': 2, '4晚': 1, '5–7晚': 0},
        6: {'完全没有': 4, '一点': 3, '有些': 2, '很大': 1, '非常大': 0},
    }
    for name in model['columns']:
        if name.startswith('SCi'):
            i = int(name[3:]); col = column(data, prefix=f'B{i}'); values = sci[i]
        elif name.startswith('PSS_'):
            i = int(name.split('_')[1]); col = column(data, number=i)
            values = {k: 4-v for k, v in pss.items()} if i in {4, 5, 7, 8} else pss
        elif name.startswith('UCLA3_'):
            i = int(name.split('_')[1]); col = column(data, number=i+10)
            values = {k: 5-v for k, v in ucla.items()} if i in {1, 5, 6, 9, 10, 15, 16, 19, 20} else ucla
        else:
            raise ValueError(f"Unknown model input: {name}")
        item[name] = mapped(data, col, values)
        mapping_rows.append({'uk_variable': name, 'pilot_column': col,
                             'response_scores': json.dumps(values, ensure_ascii=False)})
    symptom = {'完全不会': 0, '几天': 1, '一半以上的日子': 2, '几乎每天': 3}
    totals = pd.DataFrame(index=data.index)
    for target, nums in [('PHQ9_Depression', range(31, 40)), ('GAD7_Anxiety', range(41, 48))]:
        totals[target] = sum(mapped(data, column(data, number=i), symptom) for i in nums)
    sbq_maps = [
        {'从来没有': 1, '有过一闪而过的想法': 2, '至少一次制定了自杀的计划': 3, '曾经尝试自杀': 4},
        {'从来没有': 1, '很少（1次）': 2, '有时（2次）': 3, '经常（3~4次）': 4, '非常频繁（5次或更多）': 5},
        {'没有': 1, '是的，有过1次': 2, '是的，不止1次': 3},
        {'永远不可能': 0, '非常不可能': 1, '不可能': 2, '相当不可能': 3, '可能': 4, '相当可能': 5},
    ]
    totals['SBQ_Suicidal_Ideation'] = sum(mapped(data, column(data, prefix=p), m)
        for p, m in zip(['49.', '50. ', '50.你', '51.'], sbq_maps))
    for outcome, target, cutoff in zip(OUTCOMES, totals.columns, [10, 10, 7]):
        totals[outcome] = totals[target].ge(cutoff).astype(int)
    assert len(data) == 270, "Expected the eligible published pilot cohort"
    chosen = item[model['columns']].copy()
    for col in OUTCOMES:
        chosen[col] = totals[col]
    chosen.insert(0, 'source_index', data.index)
    restricted = HERE / 'restricted'; restricted.mkdir()
    chosen.to_csv(restricted / 'pilot.csv', index=False)
    pd.DataFrame(mapping_rows).to_csv(HERE / 'model/item_mapping.csv', index=False)
    audit = {
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_n': len(raw), 'included': len(data), 'excluded': int((~eligible).sum()),
        'under18': int(age.lt(18).sum()), 'missing_selected_predictors': int(chosen[model['columns']].isna().sum().sum()),
        'selected_questions': len(model['columns']), 'outcome_counts': totals[OUTCOMES].sum().astype(int).to_dict(),
        'any_positive': int(totals[OUTCOMES].max(axis=1).sum()),
        'scoring_basis': 'Original UK data descriptor states reverse scoring was implemented; SCI/PSS/UCLA item sums reproduce supplied totals. Published instrument item order and score direction used for mapping, not empirical label associations.',
        'translation_boundary': 'Content and scoring correspondence checked; formal cross-cultural measurement invariance not tested. UCLA upper frequency category is Chinese 经常 versus original always.',
        'sbq_boundary': 'Pilot item 4 has six recorded response categories scored 0-5. The original seven-category 0-6 instrument is not exactly reproduced. Labels retain the previous pilot as-administered scoring.',
    }
    (HERE / 'model/data_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
