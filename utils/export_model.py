import argparse
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from .ai4i_data import split_data, validation_folds
from .ai4i_model import (
    FALSE_POSITIVE_RATE_BUDGET,
    best_validation_model,
    tune_models,
    validate_models,
)


def export_best_model(output_path):
    """Fit the validation winner on the training partition and export its inference settings."""
    X_train, _, y_train, _, numeric_features = split_data()
    folds = validation_folds(X_train, y_train)
    models, _ = tune_models(X_train, y_train, numeric_features, folds)
    results = validate_models(models, X_train, y_train, folds)
    name = best_validation_model(results)
    pipeline = models[name].fit(X_train, y_train)

    artifact = {
        "model_name": name,
        "pipeline": pipeline,
        "input_columns": X_train.columns.tolist(),
        "score_threshold": results[name]["Score threshold"],
        "false_positive_rate_budget": FALSE_POSITIVE_RATE_BUDGET,
        "validation_metrics": results[name],
        "training_rows": len(X_train),
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("joblib", "numpy", "pandas", "scikit-learn")},
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".joblib", delete=False) as handle:
        staged_path = Path(handle.name)
    try:
        joblib.dump(artifact, staged_path, compress=3)
        staged_path.replace(output_path)
    finally:
        staged_path.unlink(missing_ok=True)

    return artifact


def main():
    parser = argparse.ArgumentParser(description="Export the best AI4I classifier from validation.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/ai4i_model.joblib"),
                        help="Path for the exported joblib artifact (default: %(default)s).")
    args = parser.parse_args()
    artifact = export_best_model(args.output)
    print(f"Exported {artifact['model_name']} to {args.output}")
    print(f"Decision score threshold: {artifact['score_threshold']:.6f}")


if __name__ == "__main__":
    main()
