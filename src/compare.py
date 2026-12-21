"""Сравнение городов и районов.

Сравниваются только общие профили (круглосуточные койки в целом и терапевтические койки):
узкопрофильные койки сосредоточены в республиканских учреждениях Ижевска.

Численность населения в сборниках не найдена, поэтому она оценивается:
население ≈ число круглосуточных коек / обеспеченность койками на 10 000 × 10 000.
Это оценка, а не официальные данные; она нужна для расчёта терапевтических коек на 10 000
и для взвешенных средних по группам территорий.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from load_data import load_data, get_series
from need_model import build_need_table

METRICS = [
    "Факт, коек на 10 000",
    "Потребность, коек на 10 000",
    "Терапевтические койки на 10 000",
    "Дней работы койки в году",
    "Среднее пребывание, дней",
    "Госпитализации на 1000",
]


def build_compare_table(df):
    table = build_need_table(df)
    beds = get_series(df, "Число круглосуточных коек")
    rate = get_series(df, "Круглосуточные койки на 10 000 нас.")
    ther = get_series(df, "Терапевтические койки")
    pop = (beds / rate * 10000).replace([np.inf, -np.inf], np.nan)
    extra = pd.concat([pop.stack().rename("Население (оценка)"), ther.stack().rename("Терапевтических коек")], axis=1).reset_index()
    out = table.merge(extra, on=["Территория", "Год"], how="left")
    out["Терапевтические койки на 10 000"] = out["Терапевтических коек"] / out["Население (оценка)"] * 10000
    return out


def weighted_mean(group, column):
    g = group.dropna(subset=[column, "Население (оценка)"])
    return np.average(g[column], weights=g["Население (оценка)"]) if len(g) else np.nan


def compare_groups(table):
    part = table[table["Тип территории"].isin(["Город", "Район"])]
    rows = []
    for (year, kind), g in part.groupby(["Год", "Тип территории"]):
        rows.append({"Год": year, "Тип территории": kind, "Территорий": len(g), **{m: weighted_mean(g, m) for m in METRICS}})
    return pd.DataFrame(rows)


def ranking(table, year=2023):
    part = table[(table["Год"] == year) & (table["Тип территории"] == "Район")].dropna(subset=["Разница (факт − потребность)"])
    cols = ["Территория", "Факт, коек на 10 000", "Потребность, коек на 10 000", "Разница (факт − потребность)"]
    return part[cols].sort_values("Разница (факт − потребность)").reset_index(drop=True)


if __name__ == "__main__":
    table = build_compare_table(load_data())
    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(exist_ok=True)
    comp, rank = compare_groups(table), ranking(table)
    comp.to_csv(out_dir / "comparison.csv", index=False, encoding="utf-8-sig")
    rank.to_csv(out_dir / "ranking_2023.csv", index=False, encoding="utf-8-sig")

    print("Города и районы (средние, взвешенные по оценке населения):")
    print(comp[comp["Год"].isin([2019, 2023])].round(1).to_string(index=False))
    print("\nРайоны 2023: наименьшая разница факт − потребность (возможная нехватка коек):")
    print(rank.head(5).round(1).to_string(index=False))
    print("\nРайоны 2023: наибольшая разница (возможный избыток коек):")
    print(rank.tail(5).round(1).to_string(index=False))
