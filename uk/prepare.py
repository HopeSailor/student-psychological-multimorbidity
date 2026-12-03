"""Prepare the public UK workbook and reproduce the benchmark partitions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ITEMS = ([f"SCi{i}" for i in range(1, 9)] +
         [f"PSS_{i}" for i in range(1, 11)] +
         [f"UCLA3_{i}" for i in range(1, 21)])
TOTALS = ["SCI_Insomnia", "PSS_Stress", "UCLA3_Loneliness"]
OUTCOMES = ["depression_risk", "anxiety_risk", "suicidal_behavior_risk"]
TARGETS = ["PHQ9_Depression", "GAD7_Anxiety", "SBQ_Suicidal_Ideation"]

def prepare(source, destination):
    raw = pd.read_excel(source)
    frame = raw.loc[raw[TARGETS].notna().all(axis=1)].copy()
    assert len(raw) == 1408 and len(frame) == 1406
    y = (frame[TARGETS].to_numpy() >= np.array([10, 10, 7])).astype(int)
    assert y.sum(0).tolist() == [662, 615, 524] and y.max(1).sum() == 865
    data = frame[ITEMS + TOTALS].copy()
    for j, name in enumerate(OUTCOMES):
        data[name] = y[:, j]
    data.insert(0, "source_index", frame.index)
    patterns = y @ np.array([1, 2, 4])
    rows = []
    for repeat, seed in enumerate([20261130, 20261201, 20261202]):
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (dev, test) in enumerate(outer.split(frame, patterns)):
            fit, cal = train_test_split(dev, test_size=.25, random_state=seed+fold,
                                       stratify=patterns[dev])
            inner, val = train_test_split(fit, test_size=.2, random_state=seed+fold+100,
                                         stratify=patterns[fit])
            for role, indices in [("fit", fit), ("calibration", cal), ("test", test),
                                  ("inner_fit", inner), ("inner_validation", val)]:
                rows.extend({"repeat": repeat, "fold": fold, "role": role,
                             "source_index": int(frame.index[i])} for i in indices)
    destination.mkdir(exist_ok=True)
    (destination / "data").mkdir(exist_ok=False)
    (destination / "outputs").mkdir(exist_ok=False)
    data.to_csv(destination / "data/uk_items_restricted.csv", index=False)
    pd.DataFrame(rows).to_csv(destination / "outputs/splits_restricted.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    prepare(args.workbook, args.output)
