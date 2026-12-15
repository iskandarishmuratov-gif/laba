import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Настройка страницы
st.set_page_config(page_title="Диагностика коронарной болезни сердца", layout="wide")

st.title("Система поддержки принятия врачебных решений")
st.markdown("""
Приложение оценивает вероятность наличия значимого стеноза коронарных артерий 
на основе клинических данных и объясняет решение модели с помощью SHAP.
""")


# --- 1. Загрузка артефактов ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/random_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")

    # Чтобы правильно закодировать данные пользователя, нам нужны названия колонок из обучения
    # Загружаем датасет и прогоняем через ту же предобработку, что и при обучении
    from preprocessing import load_data, prepare_data
    df = load_data()
    df = prepare_data(df)
    train_columns = df.drop(columns=["target"]).columns.tolist()

    return model, scaler, train_columns


model, scaler, train_columns = load_artifacts()

# --- 2. Форма ввода данных ---
st.sidebar.header("Ввод данных пациента")


def user_input_features():
    age = st.sidebar.slider("Возраст", 20, 90, 55)
    sex = st.sidebar.selectbox("Пол", options=[1, 0], format_func=lambda x: "Мужской" if x == 1 else "Женский")
    cp = st.sidebar.selectbox("Тип боли в груди", options=[1, 2, 3, 4],
                              format_func=lambda x:
                              {1: "Типичная стенокардия", 2: "Атипичная стенокардия", 3: "Неангинозная боль",
                               4: "Бессимптомная"}[x])
    trestbps = st.sidebar.slider("Артериальное давление (мм рт.ст.)", 90, 200, 120)
    chol = st.sidebar.slider("Холестерин (мг/дл)", 100, 600, 240)
    fbs = st.sidebar.selectbox("Сахар натощак > 120 мг/дл", options=[0, 1],
                               format_func=lambda x: "Да" if x == 1 else "Нет")
    restecg = st.sidebar.selectbox("Результат ЭКГ в покое", options=[0, 1, 2],
                                   format_func=lambda x: {0: "Норма", 1: "Аномалия ST-T", 2: "Гипертрофия ЛЖ"}[x])
    thalach = st.sidebar.slider("Макс. ЧСС", 70, 210, 150)
    exang = st.sidebar.selectbox("Стенокардия при нагрузке", options=[0, 1],
                                 format_func=lambda x: "Да" if x == 1 else "Нет")
    oldpeak = st.sidebar.slider("Депрессия ST (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
    slope = st.sidebar.selectbox("Наклон ST", options=[1, 2, 3],
                                 format_func=lambda x: {1: "Восходящий", 2: "Плоский", 3: "Нисходящий"}[x])
    ca = st.sidebar.slider("Кол-во крупных сосудов (0-3)", 0, 3, 0)
    thal = st.sidebar.selectbox("Талассемия", options=[3, 6, 7],
                                format_func=lambda x: {3: "Норма", 6: "Фиксированный дефект", 7: "Обратимый дефект"}[x])

    data = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    return pd.DataFrame(data, index=[0])


input_df = user_input_features()

# --- 3. Предсказание ---
if st.button("Сделать прогноз", type="primary"):
    # Кодируем данные так же, как при обучении
    categorical = ["cp", "restecg", "slope", "thal"]
    df_encoded = pd.get_dummies(input_df, columns=categorical)

    # Выравниваем колонки: если каких-то не хватает, добавляем нули
    df_encoded = df_encoded.reindex(columns=train_columns, fill_value=0)

    # Масштабируем
    X_scaled = scaler.transform(df_encoded)

    # Получаем вероятность
    proba = model.predict_proba(X_scaled)[0, 1]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Результат")
        if proba > 0.5:
            st.error(f"**Высокий риск стеноза**\n\nВероятность: {proba * 100:.1f}%")
        else:
            st.success(f"**Низкий риск стеноза**\n\nВероятность: {proba * 100:.1f}%")

        st.info("Порог принятия решения установлен на уровне 50%. Окончательный диагноз ставит врач.")

    with col2:
        st.subheader("Интерпретация решения (SHAP)")
        # Считаем SHAP для одного пациента
        explainer = shap.TreeExplainer(model)
        shap_values_raw = explainer.shap_values(X_scaled)

        # Обработка форматов (как в explain.py)
        if isinstance(shap_values_raw, list):
            shap_val_single = shap_values_raw[1][0]
            base_val_single = explainer.expected_value[1]
        elif len(shap_values_raw.shape) == 3:
            shap_val_single = shap_values_raw[0, :, 1]
            base_val_single = explainer.expected_value[1]
        else:
            shap_val_single = shap_values_raw[0]
            base_val_single = explainer.expected_value

        # Строим водопадный график
        fig, ax = plt.subplots(figsize=(10, 5))
        shap_exp = shap.Explanation(
            values=shap_val_single,
            base_values=base_val_single,
            data=df_encoded.iloc[0].values,
            feature_names=df_encoded.columns.tolist()
        )
        shap.plots.waterfall(shap_exp, show=False)

        # Выводим в Streamlit
        st.pyplot(fig)
        plt.close()
        #### streamlit run src/app.py