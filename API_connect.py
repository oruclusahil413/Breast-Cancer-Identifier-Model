import json
from pathlib import Path
import numpy as np
from Cost import Prediction
from SKLearn import Mean, Std

STATE_FILE = Path(__file__).parent / "model_state.json"


def save_model_state(w, b, threshold, metrics):
    state = {
        "w": np.asarray(w, dtype=float).tolist(),
        "b": float(b),
        "threshold": float(threshold),
        "metrics": metrics,
    }
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_model_state():
    if not STATE_FILE.exists():
        raise FileNotFoundError("model_state.json tapılmadı. Əvvəlcə Main.py işə salın.")
    data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return (
        np.array(data["w"], dtype=float),
        float(data["b"]),
        float(data["threshold"]),
        data["metrics"],
    )


def predict_one(features, w=None, b=None, threshold=None, metrics=None):
    if w is None or b is None or threshold is None or metrics is None:
        w, b, threshold, metrics = load_model_state()

    x = np.array([features], dtype=float)
    x_scaled = (x - Mean) / Std

    pred, prob = Prediction(w, b, x_scaled, threshold)
    p = float(prob[0])
    result = int(pred[0])

    return {
        "prediction": result,
        "label": "Malignant" if result == 1 else "Benign",
        "probability": round(p * 100, 2),
        "threshold": threshold,
        "model_metrics": metrics,
    }
