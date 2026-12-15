import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, roc_curve, confusion_matrix)

# Импортируем наши функции из первого файла
from preprocessing import load_data, prepare_data


def train_models():
    # 1. Загружаем и готовим данные
    df = load_data()
    df = prepare_data(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    # Делим выборку точно так же, как в preprocessing.py (random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 2. Масштабирование признаков
    # Логистической регрессии обязательно нужны отмасштабированные данные,
    # деревьям (лес, бустинг) это не критично, но хуже не сделает.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Сохраняем scaler, он понадобится для веб-приложения
    joblib.dump(scaler, "models/scaler.pkl")

    # 3. Задаем модели
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    results = {}
    plt.figure(figsize=(8, 6))

    # 4. Обучаем и тестируем каждую модель
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)

        # Предсказания (классы) и вероятности
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        # Считаем метрики
        acc = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results[name] = {
            "Accuracy": round(acc, 3),
            "ROC-AUC": round(roc_auc, 3),
            "Precision": round(prec, 3),
            "Recall": round(rec, 3),
            "F1-score": round(f1, 3)
        }

        # Строим ROC-кривую
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

        # Сохраняем модель в папку models/
        joblib.dump(model, f"models/{name.replace(' ', '_').lower()}.pkl")

        # Строим матрицу ошибок для Random Forest (или любой другой)
        if name == "Random Forest":
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
            plt.title('Матрица ошибок (Random Forest)')
            plt.xlabel('Предсказано')
            plt.ylabel('Истинное значение')
            plt.savefig('figures/confusion_matrix_rf.png', dpi=150, bbox_inches='tight')
            plt.close()

    # Завершаем и сохраняем ROC-график
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate (Ложноположительная доля)')
    plt.ylabel('True Positive Rate (Истинноположительная доля)')
    plt.title('ROC-кривые моделей')
    plt.legend(loc="lower right")
    plt.savefig('figures/roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 5. Выводим итоговую таблицу
    results_df = pd.DataFrame(results).T
    print("Результаты обучения")
    print(results_df)
    print("\nМодели сохранены в папку 'models/'")
    print("Графики сохранены в папку 'figures/'")


if __name__ == "__main__":
    train_models()