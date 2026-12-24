# AI4I 2020 Predictive Maintenance

A machine learning course project that classifies machine failures using six operating inputs. The experiments compare logistic regression and a linear SVM, measure the value of three derived features, and select alert thresholds for rare failures.

**10,000 observations · 339 failures (3.39%) · 5 stratified validation folds**

The synthetic [UCI AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) provides the target `Machine failure`. The inputs are product type, air temperature, process temperature, rotational speed, torque, and tool wear. Identifiers and failure-mode flags are excluded from model inputs.

## Quick start

Keep `ai4i2020.csv` in the repository root. From that directory, install the dependencies and start JupyterLab.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

| Notebook | What to look for |
| --- | --- |
| [01_data_understanding.ipynb](01_data_understanding.ipynb) | Data quality, class imbalance, and failure rates by product type |
| [02_data_preparation.ipynb](02_data_preparation.ipynb) | The stratified 80/20 split and failure rates across the five folds |
| [03_feature_engineering.ipynb](03_feature_engineering.ipynb) | Derived feature distributions and leave-one-feature-out ablation |
| [04_modeling_and_evaluation.ipynb](04_modeling_and_evaluation.ipynb) | Threshold comparison, precision–recall curves, confusion matrices, and error analysis |

Each notebook runs independently. The [utils/](utils/) package contains the Python modules and command-line tools.

| Module | Purpose |
| --- | --- |
| [ai4i_data.py](utils/ai4i_data.py) | Load the dataset, build the splits, and compute derived features |
| [ai4i_model.py](utils/ai4i_model.py) | Tune candidates, select alert thresholds, and rank models |
| [export_model.py](utils/export_model.py) | Train and export the validation-selected model |
| [predict.py](utils/predict.py) | Score measurements from a CSV |

## Results

The current export is **logistic regression with nine features**. It ties the six-feature model on validation recall, detecting 104 of 271 failures with 76 false alerts, and has higher out-of-fold average precision (0.496 vs. 0.459).

### Test comparison

The operating points were fixed on validation data under a 1% false positive rate budget. The test set contains 2,000 observations, including 68 failures.

| Model | Operating point | Average precision | Failures detected | False alerts | False positive rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression · 6 features | Default threshold (0.5) | 0.421 | 7 / 68 | 4 | 0.21% |
| Logistic regression · 9 features | Default threshold (0.5) | 0.464 | 12 / 68 | 9 | 0.47% |
| Logistic regression · 6 features | Validation-selected threshold | 0.421 | 24 / 68 | 21 | 1.09% |
| **Logistic regression · 9 features** | **Validation-selected threshold** | **0.464** | **23 / 68** | **16** | **0.83%** |
| Linear SVM · 9 features | Validation-selected threshold | 0.445 | 18 / 68 | 14 | 0.72% |

Changing the nine-feature logistic threshold raised detections from 12 to 23 and false alerts from 9 to 16. The six-feature model detected one additional failure and produced five additional false alerts at its validation-selected threshold. Its test false positive rate reached 1.09%.

### Validation checks

At the default 0.5 probability threshold, adding the derived features raised logistic regression's detections from 54 to 68 out of 271 validation failures, with 20 false alerts in both cases. The majority-class baseline detected 0 failures despite 96.61% accuracy.

| Ablation configuration | Mean fold AP | Change vs. all inputs |
| --- | ---: | ---: |
| All nine inputs | 0.5005 | 0.0000 |
| Six original inputs | 0.4686 | −0.0319 |
| Without temperature difference | 0.5002 | −0.0003 |
| Without estimated power | 0.4684 | −0.0321 |
| Without torque × tool wear | 0.5027 | +0.0022 |

Estimated power had the largest effect in this experiment. Removing it lowered average precision in four of the five folds.

### Error analysis

The exported model missed 45 of 68 test failures, including all 10 with a `TWF` flag and 19 of the 29 with an `HDF` flag. Product type `L` accounted for 15 of its 16 false alerts among 1,132 normal observations of that type. The dataset is synthetic, several subgroups are small, and the comparison reuses a previously reported test split.

## Export the model

Run the export module from the repository root.

```bash
python -m utils.export_model
```

This writes `artifacts/ai4i_model.joblib`. Use `--output path/to/model.joblib` to choose another destination. The artifact includes the fitted pipeline, the six raw input columns, the decision threshold, validation metrics, and package versions.

## Use the model in an application

Load the Joblib artifact once at application startup. Pass one row of raw measurements to the fitted pipeline for each prediction. Run the application with the project's `utils` package available so Joblib can resolve the feature transformation used by the model.

```python
import joblib
import pandas as pd

model = joblib.load("artifacts/ai4i_model.joblib")

measurements = {
    "Type": "M",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0,
}
row = pd.DataFrame([measurements], columns=model["input_columns"])
score = float(model["pipeline"].decision_function(row)[0])
alert = score >= model["score_threshold"]

result = {"decision_score": score, "failure_alert": alert}
```

For the current logistic model, the score represents the log-odds of failure. The saved threshold determines when the application should flag a failure.

## Evaluation protocol

1. Reserve 20% of observations for test evaluation and use five stratified folds on the other 80%.
2. Fit feature preprocessing inside each training fold. Choose regularization by mean fold AP. The current best values are `C = 1` for logistic regression and `C = 0.1` for the linear SVM. Both logistic feature sets use the same `C`.
3. Select each threshold to maximize failure recall while limiting false positives to 1% of normal validation observations.
4. Choose the export by validation recall, breaking ties with out-of-fold AP, and refit the selected model on the 8,000 training rows. Use the reserved test split to report performance.

The comparison applies binary classification from lecture B4 and labs 4–5, and regularization, feature engineering, and cross-validation from lectures B7 and B8.

## Remaining work

- [x] Add a batch prediction command that reads measurements from CSV and writes decision scores and alerts.
- [ ] Build an application that loads the Joblib artifact, accepts the six measurements, and displays the score and alert.
- [ ] Add automated checks for the input schema, feature calculations, and prediction consistency after export and reload.
- [ ] Compare class-weighted logistic regression under the same validation budget, focusing on missed `TWF` and `HDF` failures.
- [ ] Assess stability across additional stratified splits and validate the final configuration on independently collected data when available.
- [ ] Prepare the course report and oral presentation around the ablation, precision–recall comparison, and false-alert trade-off.
