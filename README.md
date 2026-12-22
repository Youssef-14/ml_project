# AI4I 2020 Predictive Maintenance

This machine learning course project classifies machine failures using operating measurements from the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). The dataset is synthetic and contains 10,000 observations, including 339 labeled failures (3.39%).

The target is `Machine failure`. The six inputs are product type, air temperature, process temperature, rotational speed, torque, and tool wear. Identifiers and failure-mode flags are excluded from model inputs to avoid relying on identifiers or information about the outcome.

## Getting started

From the repository root, install the dependencies and launch JupyterLab:

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Keep `ai4i2020.csv` beside `ai4i_data.py`. Open the notebooks in the order below and run their cells. Each notebook can also run independently.

| File | Purpose |
| --- | --- |
| [01_data_understanding.ipynb](01_data_understanding.ipynb) | Explore the dataset, class balance, and differences between the target and the failure-mode flags. |
| [02_data_preparation.ipynb](02_data_preparation.ipynb) | Select the model inputs and summarize the stratified 80/20 train/test split. |
| [03_feature_engineering.ipynb](03_feature_engineering.ipynb) | Compute and inspect the three derived features. |
| [04_modeling_and_evaluation.ipynb](04_modeling_and_evaluation.ipynb) | Compare the baselines, tune logistic regression and a linear SVM, and evaluate both models on the held-out test set. |
| [ai4i_data.py](ai4i_data.py) | Load the local CSV, reproduce the train/test split, and compute the derived features. |

## Baseline results

These are cross-validation results on the 8,000 training observations. Logistic regression uses one-hot encoding and standardization fitted within each training fold.

| Model | Accuracy | Failure recall | Failures detected | False alerts |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 96.61% | 0.00% | 0 / 271 | 0 |
| Logistic regression (6 features, threshold 0.5) | 97.04% | 19.93% | 54 / 271 | 20 |
| Logistic regression (9 features, threshold 0.5) | 97.21% | 25.09% | 68 / 271 | 20 |

The high majority-class accuracy reflects the class imbalance. With the three derived features, logistic regression detected 14 additional failures at the same probability threshold with 20 false alerts in both cases.

## Course methods and test results

The modeling notebook applies binary classification from lecture B4 and labs 4–5, and regularization and cross-validation from lectures B7 and B8. Both classifiers use the same nine inputs. Mean average precision across five stratified folds selects the regularization parameter `C`. Predictions made on the held-out fold for each training row set the score threshold for each model, maximizing failure recall under a shared experimental false positive rate budget of 1%.

The table reports results on the 2,000 test observations, including 68 failures. The validation procedure fixes the parameters and thresholds before test evaluation.

| Model | C | Average precision | Failure recall | Failures detected | False alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (6 features, threshold 0.5) | 1 | 0.421 | 10.29% | 7 / 68 | 4 |
| Logistic regression (9 features, tuned threshold) | 1 | 0.464 | 33.82% | 23 / 68 | 16 |
| Linear SVM (9 features, tuned threshold) | 0.1 | 0.445 | 26.47% | 18 / 68 | 14 |

With the validation-selected thresholds, logistic regression detected five more test failures than the SVM and generated two additional false alerts. It still missed 45 of the 68 test failures.
