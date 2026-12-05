import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


def load_xy(name):
    X = pd.read_csv(f"data/split/X_{name}.csv")
    y = pd.read_csv(f"data/split/y_{name}.csv").squeeze("columns")
    return X, y


def compute(model, X, y):
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }


def main():
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)
    metrics = {}
    for name in ["train", "test"]:
        X, y = load_xy(name)
        metrics[name] = compute(model, X, y)
    Path("reports").mkdir(exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()