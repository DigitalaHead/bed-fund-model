"""Этап 4. Имитация: сценарии и метод Монте-Карло.

Базовый год — 2023. Потребность в койках на 10 000 нас. =
    госпитализации на 1000 × средняя длительность пребывания × 10 / нормативная занятость койки.

1) Сценарии: меняем госпитализации, длительность пребывания, долю лечения в дневных стационарах.
2) Монте-Карло: годовые изменения госпитализаций и длительности пребывания берутся случайно
   из исторических изменений каждой территории (бутстрэп) и накапливаются за HORIZON лет.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from load_data import load_data
from need_model import build_need_table, NORM_DAYS

BASE_YEAR = 2023
HORIZON = 3            # до 2026 года
N_SIM = 10000
SEED = 42

# сценарий: (изменение госпитализаций, изменение длительности пребывания, доля перевода в дневные стационары)
SCENARIOS = {
    "Базовый (без изменений)": (0.00, 0.00, 0.00),
    "Рост госпитализаций +10%": (0.10, 0.00, 0.00),
    "Сокращение пребывания −10%": (0.00, -0.10, 0.00),
    "Перевод 15% в дневные стационары": (0.00, 0.00, 0.15),
    "Комбинированный": (0.05, -0.05, 0.10),
}


def need(hosp, stay, shift=0.0, norm=NORM_DAYS):
    return hosp * stay * (1 - shift) * 10 / norm


def run_scenarios(base):
    rows = []
    for _, r in base.iterrows():
        for name, (dh, ds, shift) in SCENARIOS.items():
            value = need(r["Госпитализации на 1000"] * (1 + dh), r["Среднее пребывание, дней"] * (1 + ds), shift)
            rows.append([r["Территория"], r["Тип территории"], name, value, r["Факт, коек на 10 000"]])
    out = pd.DataFrame(rows, columns=["Территория", "Тип территории", "Сценарий", "Потребность, коек на 10 000", "Факт 2023"])
    out["Разница (факт − потребность)"] = out["Факт 2023"] - out["Потребность, коек на 10 000"]
    return out


def run_monte_carlo(table, base):
    rng = np.random.default_rng(SEED)
    rows = []
    for _, r in base.iterrows():
        part = table[table["Территория"] == r["Территория"]].set_index("Год").sort_index()
        dh = part["Госпитализации на 1000"].pct_change().dropna()
        ds = part["Среднее пребывание, дней"].pct_change().dropna()
        idx = dh.index.intersection(ds.index)
        dh, ds = dh.loc[idx].replace([np.inf, -np.inf], np.nan), ds.loc[idx].replace([np.inf, -np.inf], np.nan)
        ok = dh.notna() & ds.notna()
        dh, ds = dh[ok].to_numpy(), ds[ok].to_numpy()
        if len(dh) < 3:
            continue
        pick = rng.integers(0, len(dh), size=(N_SIM, HORIZON))        # номера исторических лет
        growth_h = np.prod(1 + dh[pick], axis=1)
        growth_s = np.prod(1 + ds[pick], axis=1)
        sim = need(r["Госпитализации на 1000"] * growth_h, r["Среднее пребывание, дней"] * growth_s)
        p5, p50, p95 = np.percentile(sim, [5, 50, 95])
        rows.append([r["Территория"], r["Тип территории"], p5, p50, p95, r["Факт, коек на 10 000"], float((sim > r["Факт, коек на 10 000"]).mean())])
    return pd.DataFrame(rows, columns=["Территория", "Тип территории", "5%", "Медиана", "95%", "Факт 2023", "Вероятность дефицита"])


if __name__ == "__main__":
    table = build_need_table(load_data())
    base = table[table["Год"] == BASE_YEAR].dropna(subset=["Госпитализации на 1000", "Среднее пребывание, дней"])
    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(exist_ok=True)

    sc = run_scenarios(base)
    sc.to_csv(out_dir / "scenarios.csv", index=False, encoding="utf-8-sig")
    mc = run_monte_carlo(table, base)
    mc.to_csv(out_dir / "montecarlo.csv", index=False, encoding="utf-8-sig")

    key = ["Город", "Удмуртия"]
    print(f"Базовый год {BASE_YEAR}, норматив занятости {NORM_DAYS} дней (допущение)\n")
    print("Сценарии: потребность, коек на 10 000 нас.")
    print(sc[sc["Тип территории"].isin(key)].pivot(index="Территория", columns="Сценарий", values="Потребность, коек на 10 000").round(1).to_string())
    print(f"\nМонте-Карло на {BASE_YEAR + HORIZON} год ({N_SIM} прогонов): потребность, коек на 10 000")
    print(mc[mc["Тип территории"].isin(key)].drop(columns="Тип территории").round(2).to_string(index=False))
    print(f"\nРайонов с вероятностью дефицита выше 50%: {(mc[mc['Тип территории'] == 'Район']['Вероятность дефицита'] > 0.5).sum()} из {(mc['Тип территории'] == 'Район').sum()}")
