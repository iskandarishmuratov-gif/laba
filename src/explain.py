import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from preprocessing import load_data, prepare_data


def generate_shap_explanations():
    # 1. Загружаем данные
    df = load_data()
    df = prepare_data(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 2. Загружаем обученную модель Random Forest
    model = joblib.load("models/random_forest.pkl")
    explainer = shap.TreeExplainer(model)

    # 3. Считаем SHAP-значения
    shap_values_raw = explainer.shap_values(X_test)

    # --- Универсальная обработка форматов SHAP (для разных версий библиотеки) ---
    if isinstance(shap_values_raw, list):
        # Если вернулся список (старые версии), берем класс 1
        shap_values = shap_values_raw[1]
        base_value = explainer.expected_value[1]
    elif len(shap_values_raw.shape) == 3:
        # Если вернулся 3D-массив (новые версии), отрезаем класс 1
        shap_values = shap_values_raw[:, :, 1]
        base_value = explainer.expected_value[1]
    else:
        shap_values = shap_values_raw
        base_value = explainer.expected_value

    # --- 4. Глобальное объяснение (Summary Plot) ---
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("Глобальная важность признаков (SHAP)", pad=20)
    plt.tight_layout()
    plt.savefig("figures/shap_summary.png", dpi=150, bbox_inches='tight')
    plt.close()

    # --- 5. Локальное объяснение (Waterfall Plot) ---
    patient_idx = 0  # Берем первого пациента из тестовой выборки

    # Формируем объект Explanation, передавая строго одномерный массив значений для пациента
    shap_exp = shap.Explanation(
        values=shap_values[patient_idx],
        base_values=base_value,
        data=X_test.iloc[patient_idx].values,
        feature_names=X_test.columns.tolist()
    )

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_exp, show=False)
    plt.title(f"Объяснение решения для пациента (индекс {patient_idx})", pad=20)
    plt.tight_layout()
    plt.savefig("figures/shap_waterfall.png", dpi=150, bbox_inches='tight')
    plt.close()

    print("SHAP-объяснения успешно сгенерированы и сохранены в папку 'figures/'")


if __name__ == "__main__":
    generate_shap_explanations()