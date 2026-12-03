"""Select from UK records only and export a portable, unchanged joint model."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / "uk/benchmark"
sys.path[:0] = [str(BENCH), str(BENCH.parent)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = HERE / "model"
    if out.exists():
        raise FileExistsError("Model selection already recorded; do not overwrite it.")
    rows = []
    for path in sorted((BENCH / "outputs").glob("r*_f*/search.csv")):
        frame = pd.read_csv(path)
        part = frame[(frame.input_set.astype(str) == "9") & (frame.model == "joint_profiles")]
        row = part.sort_values(["inner_pauc", "inner_auroc"], ascending=False, kind="stable").iloc[0].to_dict()
        row["partition"] = path.parent.name
        rows.append(row)
    assert len(rows) == 15
    ranking = pd.DataFrame(rows).sort_values(
        ["inner_pauc", "inner_auroc", "repeat", "fold"], ascending=[False, False, True, True])
    winner = ranking.iloc[0]
    path = BENCH / "outputs" / winner.partition / "models_restricted/9_joint_profiles.joblib"
    saved = joblib.load(path)
    assert saved["config"] == json.loads(winner.config)
    features = saved["features"].selector
    w, b, interactions = saved["model"].model.values
    portable = {
        "columns": saved["features"].columns,
        "median": features.imputer.statistics_.tolist(),
        "mean": features.scaler.mean_.tolist(),
        "scale": features.scaler.scale_.tolist(),
        "weights": w.tolist(), "intercepts": b.tolist(),
        "interactions": interactions.tolist(),
        "calibrator": saved["calibrator"].coefficients.tolist(),
        "thresholds": saved["thresholds"], "label_cut": saved["label_cut"].tolist(),
    }
    assert len(portable["columns"]) == 9
    from predict import predict
    data = pd.read_csv(BENCH.parent / "data/uk_items_restricted.csv")
    z = saved["features"].transform(data)
    raw, margins, profiles = saved["model"].predict(z)
    replay = predict(data, portable)
    for a, c in [(raw, replay["score"]), (margins, replay["marginals"]),
                 (profiles, replay["profiles"]),
                 (saved["calibrator"].predict(raw), replay["probability"])]:
        np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-12)
    out.mkdir()
    (out / "model.json").write_text(json.dumps(portable, indent=2) + "\n")
    ranking.to_csv(out / "uk_selection.csv", index=False)
    record = {
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifact": str(path.relative_to(ROOT)), "source_sha256": digest(path),
        "portable_sha256": digest(out / "model.json"),
        "protocol_sha256": digest(HERE / "protocol.json"),
        "partition": winner.partition, "inner_pauc": float(winner.inner_pauc),
        "inner_auroc": float(winner.inner_auroc), "config": saved["config"],
        "source_code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
            [BENCH / "models.py", BENCH.parent / "joint.py", BENCH.parent / "selection.py"]},
        "uk_portable_replay_records": len(data), "uk_portable_replay_tolerance": 1e-12,
        "china_read_by_selection": False,
    }
    (out / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    print("Predictor order:", portable["columns"])


if __name__ == "__main__":
    main()
