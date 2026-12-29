# Smart Product Failure Prediction and Repair-or-Replace Recommendation System

A Python machine-learning project that estimates whether an industrial machine will experience a component failure in the next **seven days**, then recommends **CONTINUE USE**, **REPAIR**, or **REPLACE** using an explicit cost rule.

This implementation follows the submitted SmartRepair ML project report (Machine Learning BAI503, BIT, A.Y. 2026–2027). It is an academic predictive-maintenance prototype, not a certified safety or engineering decision system.

## Project workflow

1. Download five Microsoft Azure Predictive Maintenance sample CSV files.
2. Aggregate hourly telemetry into machine-day observations.
3. Engineer rolling sensor statistics, error counts and component-maintenance age.
4. Label each machine-day as positive when a failure occurs in the following 1–7 days.
5. Split data chronologically into training, validation and test periods with gaps to reduce horizon leakage.
6. Train Logistic Regression, Decision Tree and Random Forest with class weighting.
7. Calibrate probabilities and tune each model's decision threshold on validation data.
8. Select the model by validation PR-AUC; report test metrics without using the test set for selection.
9. Save the selected pipeline, print sample predictions and apply the cost-based recommendation rule.

## Dataset

Source: [Microsoft SQL Workshops – Predictive Maintenance sample](https://github.com/microsoft/sqlworkshops), directory `SQLServerAndAzureMachineLearning/ML Services for SQL Server/data`.

The downloader retrieves:
- `PdM_telemetry.csv`: hourly voltage, rotation, pressure and vibration
- `PdM_machines.csv`: machine model and age
- `PdM_errors.csv`: non-breaking error events
- `PdM_maint.csv`: component replacement events
- `PdM_failures.csv`: component failure events

The report describes 100 machines, 876,100 telemetry rows and 36,600 machine-day records. Downloaded data is kept locally in `data/` and is not committed.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py --download
python main.py --train
python main.py --demo
python main.py --plots
python -m pytest -v
```

`--train` automatically builds `data/daily_features.csv`, trains all three classifiers and saves `artifacts/smartrepair_model.joblib` and `artifacts/metrics.json`. Charts are written to `reports/`.

## Models and evaluation

- Logistic Regression: maximum 3,000 iterations
- Decision Tree: maximum depth 8, minimum leaf size 25
- Random Forest: 200 trees, minimum leaf size 5
- Balanced class weights are used because failure records are the minority class.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score and confusion matrix.

Reference test results stated in the submitted report:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.823 | 0.326 | 0.384 | 0.353 | 0.714 |
| Decision Tree | 0.772 | 0.311 | 0.669 | 0.425 | 0.848 |
| Random Forest | 0.888 | 0.563 | 0.484 | 0.521 | 0.896 |

These are values reported in the submitted report, not guaranteed outputs for every environment or dataset revision. Run the project to calculate results from downloaded files.

## Repair-or-replace decision rule

Default illustrative assumptions from the report: repair cost INR 25,000; failure loss INR 60,000; new unit cost INR 2,00,000; design life 20 years; default failure-risk threshold 0.36.

If risk is below threshold, the system returns **CONTINUE USE**. Otherwise it compares:

```text
repair_yearly = (repair_cost + risk * failure_loss) / max(design_life - age, 1)
replace_yearly = new_unit_cost / design_life
```

It returns **REPAIR** when estimated annualised repair cost is no greater than annualised replacement cost; otherwise it returns **REPLACE**. These are assumptions, not market quotations. Replace them with actual product-specific quotations before practical use.

## Important limitations

- The sample represents industrial machines, not household or consumer products.
- Rotation and error counts are proxies for usage; direct operating hours are absent.
- The sample contains no repair/replacement prices; cost inputs are illustrative.
- The prediction target is failure within seven days, not exact remaining useful life.
- False negatives remain possible. A technician must verify alerts, especially for safety-critical equipment.
- Model metrics can vary with package versions, preprocessing choices and data revisions.

## Repository structure

```text
.
├── main.py
├── requirements.txt
├── smartrepair/
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── plots.py
│   └── recommend.py
└── tests/
    ├── test_features.py
    ├── test_model.py
    └── test_recommend.py
```

## References

1. Microsoft, [SQL Workshops repository](https://github.com/microsoft/sqlworkshops) – Predictive Maintenance sample data.
2. “A Survey of Predictive Maintenance Methods: An Analysis of Prognostics via Classification and Regression,” [arXiv:2506.20090](https://arxiv.org/abs/2506.20090).
3. SmartRepair ML course project report, Machine Learning (BAI503), Department of AI & ML, Bangalore Institute of Technology, 2026–2027.
