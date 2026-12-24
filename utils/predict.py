import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd

if __package__:
    from . import ai4i_data
else:
    import ai4i_data


DEFAULT_MODEL_PATH = Path("artifacts/ai4i_model.joblib")


def predict_csv(input_path: Path, output_path: Path, model_path: Path = DEFAULT_MODEL_PATH) -> int:
    """Score an AI4I measurement CSV and return the number of predictions written."""
    if output_path.resolve() in (input_path.resolve(), model_path.resolve()):
        raise ValueError("Choose an output path distinct from the input CSV and model file.")

    try:
        artifact = joblib.load(model_path)
    except ModuleNotFoundError as error:
        if error.name != "ai4i_data":
            raise
        # Early exports stored the feature function under the old top-level module.
        sys.modules.setdefault("ai4i_data", ai4i_data)
        artifact = joblib.load(model_path)
    measurements = pd.read_csv(input_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    input_columns = artifact["input_columns"]
    missing_columns = [column for column in input_columns if column not in measurements]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    if measurements.empty:
        raise ValueError("The input CSV contains no measurement rows.")

    features = measurements[input_columns].apply(lambda column: column.str.strip())
    blank_columns = features.columns[features.eq("").any()]
    if len(blank_columns):
        raise ValueError(f"Blank values in required columns: {', '.join(blank_columns)}")

    for column in features.columns.drop("Type"):
        try:
            values = pd.to_numeric(features[column])
        except ValueError as error:
            raise ValueError(f"Expected numeric values in '{column}'.") from error
        if not np.isfinite(values).all():
            raise ValueError(f"Expected finite values in '{column}'.")
        features[column] = values

    scores = artifact["pipeline"].decision_function(features)
    predictions = measurements.assign(
        decision_score=scores,
        failure_alert=scores >= artifact["score_threshold"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".csv", delete=False) as handle:
        staged_path = Path(handle.name)
    try:
        predictions.to_csv(staged_path, index=False)
        staged_path.replace(output_path)
    finally:
        staged_path.unlink(missing_ok=True)

    return len(predictions)


def main():
    parser = argparse.ArgumentParser(description="Score a CSV with the exported AI4I model.")
    parser.add_argument("input", type=Path, help="CSV containing raw AI4I measurements.")
    parser.add_argument("output", type=Path, help="Destination CSV for the measurements and predictions.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH,
                        help="Path to the exported joblib artifact (default: %(default)s).")
    args = parser.parse_args()

    try:
        count = predict_csv(args.input, args.output, args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    print(f"Wrote {count:,} predictions to {args.output}")


if __name__ == "__main__":
    main()
