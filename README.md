# AI4I 2020 Predictive Maintenance

A predictive maintenance project that classifies machine failures using six operating inputs. The experiments compare logistic regression and a linear SVM, measure the contribution of three derived features, and select alert thresholds for rare failures.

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
| [04_modeling_and_evaluation.ipynb](04_modeling_and_evaluation.ipynb) | Threshold comparison, confusion matrices, repeated validation, and class weighting |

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

The 10 tool wear failures had a median tool wear of 212 minutes, compared with 154 minutes for the other missed failures and 142 minutes for detected failures. Still, 166 normal observations fell within the TWF wear range of 198–246 minutes. Median estimated power for the TWF group was 5.82 kW, compared with 6.24 kW for normal observations and 8.30 kW for detected failures. All 10 TWF decision scores were below the alert threshold by 0.50 to 4.36 score units. These group-level differences describe the test cases. They cannot establish why the model missed any individual failure.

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

## Additional validation experiments

### Stability across validation folds

The three models were compared at their default thresholds over five repetitions of stratified five-fold validation. Each repetition used the same folds across models and kept the selected regularization values fixed.

| Model | Mean sensitivity | Mean specificity | Mean balanced accuracy | First place |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression · 6 features | 19.63% | 99.76% | 59.70% | 0 / 5 |
| Logistic regression · 9 features | 24.50% | 99.74% | **62.12%** | **5 / 5** |
| Linear SVM · 9 features | 0.00% | 100.00% | 50.00% | 0 / 5 |

The ranking was the same in all five repetitions. The linear SVM detected zero failures at its default decision threshold.

### Class-weighted logistic regression

The nine-feature logistic regression used inverse-frequency weights computed in each training fold. Both versions used the same folds and the default probability threshold of 0.5.

| Training setup | Mean sensitivity | Mean specificity | Mean balanced accuracy | Mean false alerts per repeat |
| --- | ---: | ---: | ---: | ---: |
| Unweighted | 24.50% | 99.74% | 62.12% | 20.4 |
| Class-weighted | **83.32%** | 84.78% | **84.05%** | 1,176.0 |

Weighting increased mean detections from 66.4 to 225.8 of the 271 failures per repeat. Specificity fell by 14.96 percentage points at the default threshold. Both experiments used the 8,000 development observations.

#### Comparison at a 1% false-alert budget

The same nine-feature logistic models were compared on the same five repetitions of stratified five-fold validation. Each repetition used the out-of-fold predictions to choose a separate threshold for each model, maximizing sensitivity with at most 77 false alerts among 7,729 normal observations.

| Training setup | Mean sensitivity | Mean false positive rate | Mean failures detected out of 271 | Mean false alerts |
| --- | ---: | ---: | ---: | ---: |
| Unweighted | **38.08%** | 0.99% | **103.2** | 76.8 |
| Class-weighted | 34.54% | 0.97% | 93.6 | 75.2 |

Both models met the budget in every repetition. The unweighted model detected more failures in all five repetitions, averaging 9.6 additional detections and 1.6 additional false alerts. These results describe the operating points on the validation predictions used to choose the thresholds.

#### Test comparison at the validation-selected thresholds

The thresholds came from the original five-fold validation assignment (seed 42). Both models were refit on the 8,000 development rows and evaluated at those fixed thresholds on the 2,000 test observations, including 68 failures.

| Training setup | Decision-score threshold | Sensitivity | Failures detected | Failures missed | False alerts | False positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted | -0.737147 | **33.82%** | **23 / 68** | 45 | **16** | **0.83%** |
| Class-weighted | 2.702485 | 29.41% | 20 / 68 | 48 | 20 | 1.04% |

The unweighted model detected three more failures and produced four fewer false alerts on this test split. The class-weighted model reached a 1.04% test false positive rate after meeting the 1% limit on the reference validation folds.

### Quadratic estimated power

The current nine-feature logistic regression was compared with a variant that adds the square of standardized estimated power. Scaling was fitted within each training fold. Both models used the same regularization and five repetitions of stratified five-fold validation, with thresholds selected separately under the same 1% false-positive limit (up to 77 false alerts per repetition).

| Model | Mean sensitivity | Mean false positive rate | Mean failures detected out of 271 | Mean false alerts |
| --- | ---: | ---: | ---: | ---: |
| Current logistic regression | 38.08% | 0.99% | 103.2 | 76.8 |
| With quadratic power | **40.52%** | **0.96%** | **109.8** | **74.4** |

The quadratic variant detected more failures in all five repetitions. It averaged 6.6 additional detections and 2.4 fewer false alerts per repetition. The reported operating points were measured on the out-of-fold predictions used to choose the thresholds.

#### Test comparison and tool wear failures

Both models were refit on the 8,000 development rows and evaluated on the same 2,000 test rows with their thresholds fixed by the reference validation folds (seed 42).

| Model | Decision-score threshold | Sensitivity | Failures detected | False alerts | False positive rate | TWF detected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current logistic regression | -0.737147 | 33.82% | 23 / 68 | 16 | 0.83% | 0 / 10 |
| With quadratic power | -0.688684 | 33.82% | 23 / 68 | 14 | 0.72% | 0 / 10 |

On this test split, the quadratic term reduced false alerts by two at the same sensitivity. The models detected 20 of the same failures and three different failures each. Both missed all ten TWF cases.

### RBF SVM at the 1% false-positive limit

The RBF SVM and current unweighted logistic regression used the same nine inputs and preprocessing. A grid search on the reference five-fold validation assignment selected `C = 10` and `gamma = 0.1` for the SVM, with a mean fold average precision of 0.7713. Both models kept fixed hyperparameters across five paired repetitions. In each repetition, their thresholds were selected separately to maximize sensitivity with at most 77 false alerts among 7,729 normal observations.

| Model | Mean sensitivity | Mean false positive rate | Mean failures detected out of 271 | Mean false alerts |
| --- | ---: | ---: | ---: | ---: |
| Current logistic regression | 38.08% | 0.99% | 103.2 | 76.8 |
| RBF SVM | **74.61%** | **0.97%** | **202.2** | **75.0** |

Both models met the limit in all five repetitions. The RBF SVM detected more failures each time and averaged 99.0 additional detections with 1.8 fewer false alerts per repetition. This comparison uses the validation predictions that were also used to choose the thresholds.

#### Test comparison and tool wear failures

Both models were refit on the 8,000 development rows. Their thresholds were fixed using the reference validation folds (seed 42) and then applied to the same 2,000 test observations, including 68 failures and 10 tool wear failures (TWF).

| Model | Decision-score threshold | Sensitivity | Failures detected | False alerts | False positive rate | TWF detected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current logistic regression | -0.737147 | 33.82% | 23 / 68 | 16 | 0.83% | 0 / 10 |
| RBF SVM | -0.453781 | **75.00%** | **51 / 68** | 20 | 1.04% | **2 / 10** |

The RBF SVM detected 29 failures missed by logistic regression, including two TWF cases, and missed one failure that logistic regression detected. This yielded 28 additional detections and four additional false alerts on the test split. Its test false-positive rate was 1.04% after meeting the 1% limit on the reference validation folds.

## Remaining work

- [ ] Build an application that loads the exported Joblib model, accepts the six operating inputs, and displays the decision score and failure alert.
- [ ] Add automated tests for input validation, derived feature calculations, and prediction consistency after export and reload.
- [ ] Evaluate failure recall and the false-alert rate on an independent dataset to check how well the selected model and threshold generalize.
