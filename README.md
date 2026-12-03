# Co-occurring Psychological Risk Indicators among University Students

Analysis code for *Co-occurring Psychological Risk Indicators among University Students: Profiles and Safety-Oriented Risk Stratification*. The UK study compares 13 methods at matched question budgets. The Chinese pilot evaluates **one UK-selected nine-question joint model**, with no refitting or threshold changes in China.

## Data and access

- **UK:** obtain the original student mental-health workbook from [Figshare, version 2](https://doi.org/10.6084/m9.figshare.24052236.v2). Keep it outside the repository. Preserve the column names, order of records and numerical item codes.
- **Chinese pilot:** participant-level responses are not public because they contain sensitive mental-health and suicide-related information. Requests for de-identified data should be addressed to the corresponding author, Xiaochen Wang, as identified in the manuscript. Do not request or post records in GitHub issues.
- This repository distributes source code, run configuration and documentation only. Workbooks, processed data, participant-level scores, fitted parameters and outputs are not distributed. Aggregate results are in the paper and its Supplementary Material.

## UK development and benchmarking

Use Python 3.12 and install `pip install -r requirements.txt` in a fresh environment. XGBoost on macOS requires a compatible OpenMP runtime. Run from the repository root:

```sh
python uk/prepare.py "/path/to/UK_public_workbook.xlsx"
python uk/benchmark/smoke.py
python uk/benchmark/run.py --workers 2
python uk/benchmark/summarize.py
python uk/benchmark/check.py
```

`prepare.py` applies the three published cut-offs to complete outcome records and reproduces the three repetitions of five-fold partitioning. `uk/selection.py` selects common items on fitting data only. Model families, tuning grids and calibration are in `uk/benchmark/models.py`; the structured joint model is in `uk/joint.py`. Each method uses 3, 6 or 9 selected questions, all 38 items, or three totals derived from the same 38 items. The summary and audit scripts distinguish a unique student on the review list from a positive label correctly classified in a particular domain. For the supporting UK scale-level analyses, use `python -m src.run_analysis` in a fresh checkout.

## Select the model and evaluate the independent pilot

```sh
python pilot/select_model.py
python pilot/score.py --input "/path/to/authorised_pilot_text_export.xlsx"
python pilot/evaluate.py
python pilot/check.py
```

1. **Select in the UK.** The first command requires only local UK benchmark outputs. It selects the nine-question joint model from the 15 partitions by inner-validation high-sensitivity partial AUROC, then overall AUROC and partition order. It exports the UK imputations, scaling, fitted coefficients, calibration and thresholds to the local-only `pilot/model/model.json`, and checks numerical agreement with the fitted instance. Only load model files that you generated yourself.
2. **Map the nine items.** The model uses PSS 1, 2, 3, 5, 6; SCI 3, 6; and UCLA 4, 9. The scorer uses the original questionnaire headers and recorded answer options; it reverses PSS 5 and UCLA 9. The Chinese UCLA upper option is “often”; the fourth suicide-related item has six recorded categories (0–5). It is evaluated as administered. The workbook needs the eligibility fields and outcome items to reproduce the published evaluation; the predictor itself takes only the nine scored inputs. See Supplementary Material, Section S2, for the bilingual item mapping.
3. **Predict and evaluate.** `pilot/predict.py` exposes `predict(frame, model)` without a fitting step. It returns eight profile probabilities, three outcome marginals, a raw composite score and its UK-calibrated probability. Apply the saved composite thresholds to the **raw score**. `evaluate.py` reports the two review policies and evaluates label sensitivity separately from coverage by the composite list. `check.py` replays the original UK model and verifies prediction agreement, discrimination and review counts. `pilot/protocol.json` records the decision rules.

Generated files are **local only**. For an authorised replication use a private, access-controlled working directory. The scripts refuse to replace existing fitted or scored runs; use a fresh working copy for a new run.

Code: MIT license. UK data remain subject to the terms of their source repository.
