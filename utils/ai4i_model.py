import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

from .ai4i_data import add_engineered_features, classifier_pipeline


LOGISTIC_SIX = "Logistic regression (6 features)"
LOGISTIC_NINE = "Logistic regression (9 features)"
LINEAR_SVM = "Linear SVM"
FALSE_POSITIVE_RATE_BUDGET = 0.01


def tune_models(features, labels, numeric_features, folds):
    """Return three classifiers that accept raw measurements and the grid results."""
    derived_columns = add_engineered_features(features).columns.difference(
        features.columns, sort=False,
    )
    all_numeric_features = [*numeric_features, *derived_columns]

    c_values = [0.01, 0.1, 1.0, 10.0]
    logistic = LogisticRegression(solver="lbfgs", max_iter=1000)
    logistic_uses_alpha = "alpha" in logistic.get_params()
    logistic_parameter = "alpha" if logistic_uses_alpha else "C"
    logistic_values = [1 / c for c in c_values] if logistic_uses_alpha else c_values
    model_grids = {
        LOGISTIC_NINE: (logistic, f"logisticregression__{logistic_parameter}", logistic_values),
        LINEAR_SVM: (SVC(kernel="linear"), "svc__C", c_values),
    }

    selected = {}
    search_results = []
    for name, (classifier, parameter, values) in model_grids.items():
        classifier_steps = classifier_pipeline(all_numeric_features, classifier).steps
        pipeline = Pipeline([
            ("engineered_features", FunctionTransformer(add_engineered_features)),
            *classifier_steps,
        ])
        search = GridSearchCV(
            pipeline, {parameter: values}, scoring="average_precision",
            cv=folds, refit=False, error_score="raise",
        )
        search.fit(features, labels)
        selected[name] = clone(pipeline).set_params(**search.best_params_)
        search_results.append(pd.DataFrame({
            "Model": name,
            "C": c_values,
            "Mean fold AP": search.cv_results_["mean_test_score"],
            "Fold AP SD": search.cv_results_["std_test_score"],
            "Selected": np.arange(len(c_values)) == search.best_index_,
        }))

    tuned_logistic = selected[LOGISTIC_NINE].named_steps["logisticregression"]
    models = {
        LOGISTIC_SIX: classifier_pipeline(numeric_features, clone(tuned_logistic)),
        **selected,
    }
    return models, pd.concat(search_results, ignore_index=True)


def classification_metrics(labels, scores, threshold):
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(precision_score(labels, predictions, zero_division=0)),
        "Failure recall": float(recall_score(labels, predictions)),
        "Average precision": float(average_precision_score(labels, scores)),
        "False positive rate": float(fp / (fp + tn)),
        "False alerts": int(fp),
        "Missed failures": int(fn),
        "Detected failures": int(tp),
    }


def validate_models(models, features, labels, folds):
    """Select a threshold per model from out-of-fold predictions."""
    results = {}
    for name, model in models.items():
        scores = cross_val_predict(
            model, features, labels, cv=folds, method="decision_function",
        )
        fpr, recall, candidates = roc_curve(labels, scores, drop_intermediate=False)
        eligible = fpr <= FALSE_POSITIVE_RATE_BUDGET
        # Candidates are in descending order, so argmax keeps the strictest tied threshold.
        threshold = float(candidates[eligible][recall[eligible].argmax()])
        results[name] = {
            "Score threshold": threshold,
            **classification_metrics(labels, scores, threshold),
        }
    return results


def best_validation_model(results):
    """Rank by failure recall at the budget, with average precision as the tiebreaker."""
    return max(results, key=lambda name: (
        results[name]["Failure recall"], results[name]["Average precision"],
    ))
