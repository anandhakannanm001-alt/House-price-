import json
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import build_pipeline, load_data, split_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"


def train_and_save() -> dict:
    df = load_data()
    x_train, x_test, y_train, y_test = split_data(df)

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    metrics = {
        "r2": round(r2_score(y_test, predictions), 4),
        "mae": round(mean_absolute_error(y_test, predictions), 2),
        "rmse": round(mean_squared_error(y_test, predictions) ** 0.5, 2),
        "train_samples": len(x_train),
        "test_samples": len(x_test),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print("Model saved to", MODEL_PATH)
    print("Metrics:", metrics)
    return metrics


if __name__ == "__main__":
    train_and_save()
