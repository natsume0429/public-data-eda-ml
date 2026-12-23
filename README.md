# Public Data EDA + ML: Wine Cultivar Classification

Exploratory analysis and a model comparison on a public dataset,
with a validation design chosen before looking at results: stratified
hold-out split, 5-fold cross-validation on the training set for model
selection, and standardisation inside each pipeline to prevent
leakage.

## Data source

The **Wine recognition dataset** from the UCI Machine Learning
Repository (Forina et al.), loaded offline from the copy bundled with
scikit-learn (`sklearn.datasets.load_wine`) — no download and no
network access. It contains **178 wine samples** from three cultivars
(`class_0`: 59, `class_1`: 71, `class_2`: 48) grown in the same region
of Italy, each described by 13 numeric chemical features (alcohol,
malic acid, ash, magnesium, phenols, flavanoids, colour intensity,
hue, proline, and others). No missing values, no duplicated rows.
See `DATA_DICTIONARY` in `src/load_data.py`.

## Pipeline

```
src/load_data.py       ->  data/wine.csv          (178 rows, from sklearn)
src/eda.py             ->  outputs/*.png, outputs/eda_summary.md
src/train_model.py     ->  outputs/metrics.json + comparison/confusion/
                           importance charts
notebooks/01_eda.ipynb ->  executed EDA notebook (same helpers as src/)
tests/                 ->  pytest suite for loading, EDA, and modeling
```

## Exploratory findings

Full tables: [`outputs/eda_summary.md`](outputs/eda_summary.md)

- Classes are reasonably balanced (33% / 40% / 27%), so macro-averaged
  metrics are meaningful without resampling tricks.
- Cultivar means differ a lot on a few features: flavanoids
  **2.98 / 2.08 / 0.78** and proline **1116 / 520 / 630** for
  class_0 / class_1 / class_2; colour intensity is highest in class_2
  (7.40 vs 5.53 / 3.09). Two features already separate the classes
  visibly (chart below).
- Strongest feature correlations: total phenols vs flavanoids
  **r = 0.87**, flavanoids vs OD280/OD315 **r = 0.79** — the phenolic
  features carry overlapping information, which matters when reading
  feature importance.
- Feature scales differ by orders of magnitude (proline in the
  hundreds, hue near 1), so scaling is essential for logistic
  regression and SVM, and is done inside the pipeline.

![Flavanoids vs colour intensity](outputs/scatter_flavanoids_color.png)

![Feature correlations](outputs/correlation_heatmap.png)

## Validation design

Fixed before modelling:

- Stratified **75/25 hold-out split** (train 133 / test 45, seed 42);
  the hold-out set is used once, for final reporting.
- **Model selection by stratified 5-fold cross-validation on the
  training set only**, scored by macro F1.
- `StandardScaler` inside every pipeline, so validation folds and the
  hold-out set never influence training statistics.
- Four models with default hyperparameters (no tuning on this small
  dataset, to avoid overfitting the validation scheme itself).

## Results

From [`outputs/metrics.json`](outputs/metrics.json):

| Model | CV macro F1 (mean ± std) | Hold-out accuracy | Hold-out macro F1 | Hold-out log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.978 ± 0.018 | 1.000 | 1.000 | 0.067 |
| SVM (RBF, calibrated) | **0.992 ± 0.015** | 0.978 | 0.976 | 0.092 |
| Random forest | 0.985 ± 0.029 | 1.000 | 1.000 | 0.128 |
| Gradient boosting | 0.951 ± 0.043 | 0.978 | 0.980 | 0.142 |

![Model comparison](outputs/model_comparison.png)

Reading these honestly: the cultivars are well separated, so every
model is near the ceiling and the differences are within noise. The
SVM was selected by the pre-declared CV rule, then made the single
hold-out error (44/45 correct; one class_2 sample predicted as
class_1), while logistic regression and random forest happened to get
the hold-out set perfect. Picking the "winner" from the hold-out set
after the fact would be exactly the leakage the design exists to
prevent — with 45 test samples, one sample is 2.2 accuracy points.

Permutation importance for the CV-selected SVM (drop in hold-out
macro F1 when a feature is shuffled, 20 repeats) ranks flavanoids
(0.061), proline (0.051), and OD280/OD315 (0.035) highest — consistent
with the EDA class means, though correlated phenolic features share
credit, so the ranking should not be read as causal.

![Confusion matrix](outputs/confusion_matrix.png)

![Permutation importance](outputs/permutation_importance.png)

## Limitations

- **Tiny, single-source dataset.** 178 samples from one region and era;
  near-perfect scores say more about class separation in this dataset
  than about performance on new wines, instruments, or vintages.
- **No external validation.** CV and hold-out both come from the same
  178 rows; there is no truly untouched data source.
- **Default hyperparameters.** No tuning was done deliberately, but a
  production model would tune inside nested CV, not on the hold-out.
- **Importance is associational.** Permutation importance with
  correlated features (r up to 0.87) understates each correlated
  feature's contribution and shows no causal effect.
- **Class labels are anonymised** (`class_0/1/2` as distributed by
  scikit-learn); no claim is made about named cultivars.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.load_data       # writes data/wine.csv (offline, from sklearn)
python -m src.eda             # writes charts + outputs/eda_summary.md
python -m src.train_model     # writes outputs/metrics.json + charts
python -m pytest -q           # 6 tests
```

Requires Python 3.10+. CI (GitHub Actions) runs the tests and the full
pipeline on Python 3.10 and 3.12.

## Project structure

```
.
├── .github/workflows/ci.yml
├── data/wine.csv               # exported from sklearn's bundled copy
├── notebooks/01_eda.ipynb      # executed EDA notebook
├── outputs/                    # charts, eda_summary.md, metrics.json
├── src/
│   ├── load_data.py            # dataset loading + data dictionary
│   ├── eda.py                  # class balance, means, correlations, charts
│   └── train_model.py          # CV model selection + hold-out evaluation
├── tests/test_pipeline.py
├── requirements.txt
├── requirements-dev.txt
└── LICENSE                     # MIT
```
