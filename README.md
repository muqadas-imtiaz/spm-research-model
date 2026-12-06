# Sprint Delay Prediction (SPM Research Model)

> **Paper:** An Explainable Machine Learning Framework for Early Prediction of Schedule Delays in Agile Software Projects  
> **Status:** Manuscript in preparation.

Code and results for predicting whether an agile sprint will be **closed late**
(`Complete_Date > End_Date`) from information available **at sprint start**,
using the public [TAWOS](https://github.com/SOLAR-group/TAWOS) dataset.

## Task
- **Target (`Delay`)**: 1 if a closed sprint was completed after its planned end date, else 0.
- **Features (9)**: sprint duration, issue count, bug / story / task counts, high-priority count,
  issues with story points, total story points, story-point coverage.
  Story points are reconstructed from change history as of sprint start (no look-ahead leakage).
- **Filtering**: closed sprints with valid dates and planned duration between 3 and 30 days.
- **Split**: chronological 80/20 (train on earlier sprints, test on later ones).
- **Models**: Logistic Regression, Random Forest, XGBoost, plus a majority-class baseline.
  SHAP is used to explain XGBoost.

## Results (test set: 638 sprints, 427 delayed / 211 on time)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Balanced Acc. | MCC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.519 | 0.707 | 0.480 | 0.572 | 0.531 | 0.539 | 0.073 | 0.732 |
| Random Forest | 0.672 | 0.738 | 0.792 | 0.764 | 0.690 | 0.611 | 0.233 | 0.808 |
| XGBoost | 0.641 | 0.781 | 0.644 | 0.706 | 0.683 | 0.640 | 0.264 | 0.812 |
| Majority baseline (always "delayed") | 0.669 | 0.669 | 1.000 | 0.802 | n/a | 0.500 | 0.000 | n/a |

**Reading these honestly:** the classes are imbalanced (about 67% delayed), so the majority baseline
has the highest accuracy and F1. The learned models are better on threshold-independent and
imbalance-aware metrics (ROC-AUC, balanced accuracy, MCC), and XGBoost is best on those, but the
signal is modest. Removing sprint duration drops XGBoost ROC-AUC from 0.683 to 0.585
(`results/feature_ablation_results.csv`).

SHAP plots: `results/shap_summary.png`, `results/shap_feature_importance.png`.

## Repository structure
```
src/        pipeline scripts
data/       sprint_dataset_final.csv (derived sprint-level dataset, ~0.45 MB)
results/    metrics (CSV), predictions, SHAP outputs
```

## Reproduce
```bash
pip install -r requirements.txt

# Train and evaluate (uses the included derived dataset). Run from the repo root:
python src/train_models.py
```

To rebuild the dataset from scratch, download the raw TAWOS export (`all_issues.tsv`,
`changelog.tsv`, plus `sprints.csv` from `src/extract_sprints.py`) into `data/raw/`
(these files are large and not stored in this repo), then run:
```bash
python src/build_sprint_dataset.py
```
All models use `random_state=42`.

## Data
Derived from TAWOS (Tawosi et al.). Please cite the original dataset when using this work.
Raw TAWOS files are not redistributed here.

## Citation
See `CITATION.cff`.

## License
MIT. See `LICENSE`.
