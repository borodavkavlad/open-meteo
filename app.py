import os
import datetime as dt

import numpy as np
import pandas as pd
import requests
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(page_title="Прогноз опадів (Open-Meteo)", layout="wide")
st.title("🌧️ Прогноз опадів (Open-Meteo + ML) — стабільна версія")

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "weather_daily.csv")


# ---------------------------
# OPEN-METEO CLIENT
# ---------------------------
def fetch_daily(latitude: float, longitude: float, start_date: str, end_date: str, daily_vars: list[str], timezone="Europe/Kyiv") -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(daily_vars),
        "timezone": timezone,
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    daily = js.get("daily", {})
    if not daily or "time" not in daily:
        raise ValueError("Open-Meteo повернув порожні daily-дані (перевір дати/координати).")

    df = pd.DataFrame(daily)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def fetch_training_data(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    daily_vars = [
        "precipitation_sum",   # MUST
        "rain_sum",            # MUST
        "snowfall_sum",
        "temperature_2m_max",
        "temperature_2m_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "weathercode",
        "sunshine_duration",
        "daylight_duration",
        "et0_fao_evapotranspiration",
    ]
    return fetch_daily(lat, lon, start_date, end_date, daily_vars)


def fetch_forecast_features(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    # тільки фічі без precipitation_sum/rain_sum
    daily_vars = [
        "temperature_2m_max",
        "temperature_2m_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "weathercode",
        "sunshine_duration",
        "daylight_duration",
        "et0_fao_evapotranspiration",
    ]
    return fetch_daily(lat, lon, start_date, end_date, daily_vars)


# ---------------------------
# FEATURES
# ---------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month"] = out["time"].dt.month
    out["day_of_year"] = out["time"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)
    return out


def build_train_frame(df_raw: pd.DataFrame, use_lags: bool = True) -> pd.DataFrame:
    df = df_raw.copy()

    # label
    if "precipitation_sum" not in df.columns:
        raise ValueError("Немає precipitation_sum у даних — без цього не створити label.")
    df["label"] = (df["precipitation_sum"] > 0).astype(int)

    df = add_time_features(df)

    # лаги/роллінги — ТІЛЬКИ якщо даних достатньо
    if use_lags:
        for col in ["precipitation_sum", "rain_sum", "snowfall_sum"]:
            if col in df.columns:
                df[f"{col}_lag1"] = df[col].shift(1)
                df[f"{col}_lag2"] = df[col].shift(2)
                df[f"{col}_roll3_sum"] = df[col].rolling(3).sum()
                df[f"{col}_roll7_sum"] = df[col].rolling(7).sum()

    df = df.dropna().reset_index(drop=True)
    return df


def build_forecast_frame(df_fc: pd.DataFrame) -> pd.DataFrame:
    df = df_fc.copy()
    df = add_time_features(df)
    return df


def select_feature_cols(df: pd.DataFrame) -> list[str]:
    drop_cols = {"time", "label"}
    return [c for c in df.columns if c not in drop_cols]


# ---------------------------
# MODEL
# ---------------------------
def make_model(model_name: str) -> Pipeline:
    if model_name == "logreg":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ])
    else:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=350,
                random_state=42,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
            )),
        ])


def eval_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float):
    pred = (proba >= threshold).astype(int)
    m = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    try:
        m["roc_auc"] = float(roc_auc_score(y_true, proba))
    except ValueError:
        m["roc_auc"] = float("nan")
    cm = confusion_matrix(y_true, pred)
    return m, cm


def train_timeseries(df_train: pd.DataFrame, model_name: str, threshold: float):
    feature_cols = select_feature_cols(df_train)
    X = df_train[feature_cols]
    y = df_train["label"].astype(int).to_numpy()

    n = len(X)
    if n < 15:
        raise ValueError(f"Замало даних після фіч ({n}). Візьми більший період (мін 90 днів).")

    # авто-спліти щоб ніколи не впасти
    n_splits = min(5, n - 1)
    tss = TimeSeriesSplit(n_splits=n_splits)

    pipe = make_model(model_name)

    last_m, last_cm = None, None
    for tr_idx, te_idx in tss.split(X):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        last_m, last_cm = eval_metrics(y_te, proba, threshold)

    # фінальне навчання на всіх даних
    pipe.fit(X, y)

    return pipe, feature_cols, last_m, last_cm


# ---------------------------
# UI
# ---------------------------
left, right = st.columns(2)

with left:
    st.subheader("1) Дані")
    lat_default, lon_default = 50.4501, 30.5234  # Kyiv
    lat = st.number_input("Latitude", value=lat_default, format="%.6f")
    lon = st.number_input("Longitude", value=lon_default, format="%.6f")

    start_date = st.date_input("Start date (train)", value=dt.date(2024, 1, 1))
    end_date = st.date_input("End date (train)", value=dt.date(2024, 7, 1))

    st.caption("Рекомендація: період 90–180 днів мінімум.")

    uploaded = st.file_uploader("Або завантаж CSV", type=["csv"])
    btn_fetch = st.button("📥 Отримати дані з Open-Meteo і зберегти CSV")

with right:
    st.subheader("2) Модель")
    model_name = st.selectbox("Алгоритм", ["rf", "logreg"], format_func=lambda x: "RandomForest" if x == "rf" else "Logistic Regression")
    threshold = st.slider("Threshold (поріг)", 0.05, 0.95, 0.50, 0.05)

    use_lags = st.checkbox("Використовувати лаги/rolling (краще, але треба більше даних)", value=True)

    btn_train = st.button("🧠 Навчити модель")
    btn_predict = st.button("🔮 Прогноз на завтра")

# load data
df_raw = None
if uploaded is not None:
    df_raw = pd.read_csv(uploaded)
    if "time" in df_raw.columns:
        df_raw["time"] = pd.to_datetime(df_raw["time"])
    st.success("CSV завантажено ✅")
elif os.path.exists(CSV_PATH):
    df_raw = pd.read_csv(CSV_PATH)
    if "time" in df_raw.columns:
        df_raw["time"] = pd.to_datetime(df_raw["time"])
    st.info(f"Знайдено локальний датасет: {CSV_PATH}")

if btn_fetch:
    if start_date > end_date:
        st.error("Start date > End date — виправ дати.")
    else:
        try:
            with st.spinner("Тягну дані з Open-Meteo..."):
                df_raw = fetch_training_data(float(lat), float(lon), str(start_date), str(end_date))
            os.makedirs(DATA_DIR, exist_ok=True)
            df_raw.to_csv(CSV_PATH, index=False)
            st.success(f"Збережено: {CSV_PATH} ✅")
        except Exception as e:
            st.error(f"Не вийшло отримати дані: {e}")

if df_raw is not None:
    st.subheader("Preview")
    st.write(df_raw.tail(10))

# session state for model
if "pipe" not in st.session_state:
    st.session_state.pipe = None
    st.session_state.feature_cols = None
    st.session_state.threshold = None

if btn_train:
    if df_raw is None:
        st.error("Спочатку завантаж або отримай дані.")
    else:
        try:
            with st.spinner("Готую фічі..."):
                df_train = build_train_frame(df_raw, use_lags=use_lags)

            st.write("df_train shape:", df_train.shape)
            if df_train.empty:
                st.error("Після підготовки фіч дані стали порожні. Зроби більший період або вимкни лаги.")
            else:
                with st.spinner("Навчаю модель..."):
                    pipe, feature_cols, metrics, cm = train_timeseries(df_train, model_name, threshold)

                st.session_state.pipe = pipe
                st.session_state.feature_cols = feature_cols
                st.session_state.threshold = threshold

                st.success("Модель навчено ✅")

                st.subheader("Метрики (останній фолд TimeSeriesSplit)")
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                c2.metric("Precision", f"{metrics['precision']:.3f}")
                c3.metric("Recall", f"{metrics['recall']:.3f}")
                c4.metric("F1", f"{metrics['f1']:.3f}")
                c5.metric("ROC AUC", "nan" if pd.isna(metrics["roc_auc"]) else f"{metrics['roc_auc']:.3f}")

                st.write("Confusion matrix (TN FP / FN TP):")
                st.write(cm)

        except Exception as e:
            st.error(f"Помилка навчання: {e}")

if btn_predict:
    if st.session_state.pipe is None:
        st.error("Спочатку навчи модель.")
    else:
        try:
            today = dt.date.today()
            tomorrow = today + dt.timedelta(days=1)

            with st.spinner("Тягну прогнозні фічі на завтра..."):
                df_fc_raw = fetch_forecast_features(float(lat), float(lon), str(today), str(tomorrow))

            df_fc = build_forecast_frame(df_fc_raw)
            row = df_fc.tail(1).copy()

            # привести рядок до потрібних колонок (якщо якихось нема — буде NaN і імпьютер заповнить)
            for col in st.session_state.feature_cols:
                if col not in row.columns:
                    row[col] = np.nan

            X_row = row[st.session_state.feature_cols]
            proba = float(st.session_state.pipe.predict_proba(X_row)[:, 1][0])
            will_rain = proba >= st.session_state.threshold

            st.subheader("Прогноз")
            st.write(f"Дата: **{row['time'].iloc[0].date()}**")
            st.write(f"Ймовірність опадів: **{proba:.3f}** (threshold={st.session_state.threshold:.2f})")

            if will_rain:
                st.success("✅ Очікуються опади")
            else:
                st.info("⛅ Опадів не очікується")

        except Exception as e:
            st.error(f"Помилка прогнозу: {e}")