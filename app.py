"""Этап 6. Дашборд. Запуск: streamlit run app.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from load_data import load_data
from need_model import build_need_table, NORM_DAYS
from forecast import METHODS, HORIZON, forecast_series
from simulate import need, run_monte_carlo, BASE_YEAR
from compare import build_compare_table, compare_groups, ranking, METRICS

st.set_page_config(page_title="Коечный фонд Удмуртии", layout="wide")
st.title("Потребность в коечном фонде: Удмуртия, 2017–2023")


@st.cache_data
def get_data():
    return load_data()


@st.cache_data
def get_need(norm):
    return build_need_table(get_data(), norm)


@st.cache_data
def get_compare():
    return build_compare_table(get_data())


df = get_data()
# --- фильтры (боковая панель)
st.sidebar.header("Фильтры")
norm = st.sidebar.slider("Норматив занятости койки, дней в году", 300, 365, NORM_DAYS)
table = get_need(norm)
territories = sorted(table["Территория"].unique())
chosen = st.sidebar.multiselect("Территории", territories, default=["г. Ижевск", "Удмуртия"])
years = st.sidebar.slider("Годы", 2017, 2023, (2017, 2023))
st.sidebar.caption("Норматив занятости 330 дней — допущение, подтверждается с руководителем.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Динамика", "Прогноз", "Сценарии", "Города и районы", "Данные"])

# --- 1. Динамика
with tab1:
    part = table[table["Территория"].isin(chosen) & table["Год"].between(*years)]
    long = part.melt(id_vars=["Территория", "Год"], value_vars=["Факт, коек на 10 000", "Потребность, коек на 10 000"], var_name="Показатель", value_name="Коек на 10 000")
    fig = px.line(long, x="Год", y="Коек на 10 000", color="Территория", line_dash="Показатель", markers=True)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(part[["Территория", "Год", "Факт, коек на 10 000", "Потребность, коек на 10 000", "Разница (факт − потребность)", "Дней работы койки в году"]].round(1), width="stretch")

# --- 2. Прогноз
with tab2:
    c1, c2 = st.columns(2)
    terr = c1.selectbox("Территория", territories, index=territories.index("г. Ижевск"))
    ind = c2.selectbox("Показатель", ["Потребность, коек на 10 000", "Факт, коек на 10 000"])
    s = table[table["Территория"] == terr].set_index("Год")[ind].sort_index()
    if len(s) < 7 or s.isna().any():
        st.warning("В этом ряду есть пропуски, прогноз не строится.")
    else:
        y, yrs = s.to_numpy(float), s.index.to_numpy()
        best, errors, fc = forecast_series(y, yrs)
        fyears = [int(yrs[-1]) + k for k in range(1, HORIZON + 1)]
        fig = go.Figure()
        fig.add_scatter(x=yrs, y=y, mode="lines+markers", name="Факт (история)")
        for name, fn in METHODS.items():
            fig.add_scatter(x=[yrs[-1]] + fyears, y=[y[-1]] + list(fn(y, HORIZON)), mode="lines", name=name, line=dict(dash="solid" if name == best else "dot"))
        fig.update_layout(yaxis_title="Коек на 10 000")
        st.plotly_chart(fig, width="stretch")
        st.write(f"Лучший метод на проверочных годах: **{best}**")
        st.dataframe(pd.DataFrame({"Метод": list(errors), "Ошибка MAE на 2022–2023": [round(v, 2) for v in errors.values()]}), width="stretch")
        st.caption("В ряду 7 точек, 2020 и 2022 годы нарушают тренд: прогноз ориентировочный.")

# --- 3. Сценарии
with tab3:
    c1, c2, c3 = st.columns(3)
    dh = c1.slider("Изменение госпитализаций, %", -30, 30, 0) / 100
    ds = c2.slider("Изменение длительности пребывания, %", -30, 30, 0) / 100
    shift = c3.slider("Доля перевода в дневные стационары, %", 0, 50, 0) / 100
    base = table[(table["Год"] == BASE_YEAR) & table["Территория"].isin(chosen)].dropna(subset=["Госпитализации на 1000", "Среднее пребывание, дней"])
    scen = base[["Территория", "Факт, коек на 10 000", "Потребность, коек на 10 000"]].copy()
    scen["Потребность в сценарии"] = need(base["Госпитализации на 1000"] * (1 + dh), base["Среднее пребывание, дней"] * (1 + ds), shift, norm)
    scen["Разница (факт − сценарий)"] = scen["Факт, коек на 10 000"] - scen["Потребность в сценарии"]
    bars = scen.melt(id_vars="Территория", value_vars=["Факт, коек на 10 000", "Потребность, коек на 10 000", "Потребность в сценарии"], var_name="Показатель", value_name="Коек на 10 000")
    st.plotly_chart(px.bar(bars, x="Территория", y="Коек на 10 000", color="Показатель", barmode="group"), width="stretch")
    st.dataframe(scen.round(1), width="stretch")
    st.subheader(f"Монте-Карло на {BASE_YEAR + HORIZON} год")
    mc = run_monte_carlo(table, table[table["Год"] == BASE_YEAR].dropna(subset=["Госпитализации на 1000", "Среднее пребывание, дней"]))
    st.dataframe(mc[mc["Территория"].isin(chosen)].drop(columns="Тип территории").round(2), width="stretch")
    st.caption("5%–95% — диапазон потребности по 10 000 прогонам; вероятность дефицита — доля прогонов, где потребность выше факта 2023 года.")

# --- 4. Города и районы
with tab4:
    comp = compare_groups(get_compare())
    metric = st.selectbox("Показатель", METRICS)
    st.plotly_chart(px.line(comp, x="Год", y=metric, color="Тип территории", markers=True), width="stretch")
    st.subheader("Районы: разница факт − потребность, 2023")
    rk = ranking(get_compare())
    st.plotly_chart(px.bar(rk, x="Разница (факт − потребность)", y="Территория", orientation="h"), width="stretch")
    st.caption("Население оценено как число коек / обеспеченность × 10 000 (в сборниках его нет). Сравниваются только общие профили.")

# --- 5. Данные
with tab5:
    c1, c2 = st.columns(2)
    sec = c1.selectbox("Раздел", sorted(df["Раздел"].unique()))
    inds = sorted(df[df["Раздел"] == sec]["Показатель"].unique())
    ind2 = c2.multiselect("Показатели", inds, default=inds[:1])
    view = df[(df["Раздел"] == sec) & df["Показатель"].isin(ind2) & df["Территория"].isin(chosen) & df["Год"].between(*years)]
    st.dataframe(view, width="stretch")
    st.download_button("Скачать CSV", view.to_csv(index=False).encode("utf-8-sig"), "data.csv", "text/csv")
