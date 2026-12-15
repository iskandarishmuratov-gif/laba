import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]

def load_data(path="data/processed.cleveland.data"):
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    return df

def prepare_data(df):
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    df["ca"] = df["ca"].fillna(df["ca"].median())
    df["thal"] = df["thal"].fillna(df["thal"].median())
    categorical = ["cp", "restecg", "slope", "thal"]
    df = pd.get_dummies(df, columns=categorical, drop_first=True)
    return df

if __name__ == "__main__":
    df = load_data()
    df = prepare_data(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("Размер train:", X_train.shape)
    print("Размер test:", X_test.shape)
    print("Распределение классов в train:", y_train.value_counts().to_dict())