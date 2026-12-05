from pathlib import Path
import pandas as pd
import yaml


def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def process(df, threshold):
    df = df.select_dtypes(include="number").dropna()
    corr = df.corr()["SalePrice"].abs()
    columns = corr[corr > threshold].index.tolist()
    return df[columns]


def main():
    params = load_params()
    df = pd.read_csv("data/raw/data.csv")
    df = process(df, params["process"]["corr_threshold"])
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/processed/dataset.csv", index=False)
    print("Colonnes gardées :", df.shape[1], "| Lignes :", df.shape[0])


if __name__ == "__main__":
    main()