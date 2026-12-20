"""Экстраполяция динамических рядов 2017–2023 на 2024–2026.

Три метода: наивный (последнее значение), линейный тренд, метод Хольта
(двойное экспоненциальное сглаживание). Метод выбирается отдельно для каждого ряда
по ошибке на отложенных последних годах (обучение 2017–2021, проверка 2022–2023).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from load_data import load_data
from need_model import build_need_table

HORIZON = 3          # лет вперёд
HOLDOUT = 2          # последних лет для проверки
INDICATORS = ["Потребность, коек на 10 000", "Факт, коек на 10 000"]


def naive(y, h):
    return np.repeat(y[-1], h)


def linear(y, h):
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    return intercept + slope * (len(y) - 1 + np.arange(1, h + 1))


def holt(y, h):
    """Метод Хольта: уровень и тренд, параметры подбираются перебором по сумме квадратов ошибок."""
    best = None
    for alpha in np.arange(0.1, 1.0, 0.1):
        for beta in np.arange(0.1, 1.0, 0.1):
            level, trend = y[0], y[1] - y[0]
            sse = 0.0
            for value in y[1:]:
                pred = level + trend
                sse += (value - pred) ** 2
                new_level = alpha * value + (1 - alpha) * (level + trend)
                trend = beta * (new_level - level) + (1 - beta) * trend
                level = new_level
            if best is None or sse < best[0]:
                best = (sse, level, trend)
    _, level, trend = best
    return level + trend * np.arange(1, h + 1)


METHODS = {"Наивный": naive, "Линейный тренд": linear, "Хольт": holt}


def forecast_series(y, years):
    """Возвращает (лучший метод, ошибки методов, прогноз)."""
    train, test = y[:-HOLDOUT], y[-HOLDOUT:]
    errors = {name: np.mean(np.abs(fn(train, HOLDOUT) - test)) for name, fn in METHODS.items()}
    best = min(errors, key=errors.get)
    return best, errors, METHODS[best](y, HORIZON)


if __name__ == "__main__":
    table = build_need_table(load_data())
    rows, errs, skipped = [], [], 0
    for terr, part in table.groupby("Территория"):
        for ind in INDICATORS:
            s = part.set_index("Год")[ind].sort_index()
            if len(s) < 7 or s.isna().any():
                skipped += 1
                continue
            y, years = s.to_numpy(float), s.index.to_numpy()
            best, e, fc = forecast_series(y, years)
            errs.append({"Территория": terr, "Показатель": ind, **e, "Лучший метод": best})
            kind = part["Тип территории"].iloc[0]
            for yr, v in zip(years, y):
                rows.append([terr, kind, ind, int(yr), v, "факт", ""])
            for k, v in enumerate(fc, 1):
                rows.append([terr, kind, ind, int(years[-1]) + k, v, "прогноз", best])

    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(exist_ok=True)
    cols = ["Территория", "Тип территории", "Показатель", "Год", "Значение", "Тип", "Метод"]
    pd.DataFrame(rows, columns=cols).to_csv(out_dir / "forecast.csv", index=False, encoding="utf-8-sig")
    err = pd.DataFrame(errs)
    err.to_csv(out_dir / "forecast_errors.csv", index=False, encoding="utf-8-sig")

    print(f"Рядов спрогнозировано: {len(err)}, пропущено (есть пропуски): {skipped}")
    print("\nСредняя абсолютная ошибка на проверочных годах (коек на 10 000):")
    print(err.groupby("Показатель")[list(METHODS)].mean().round(2).to_string())
    print("\nСколько раз метод оказался лучшим:")
    print(err.groupby("Показатель")["Лучший метод"].value_counts().unstack(fill_value=0).to_string())
    print("\nПрогноз на 2026 год, города и республика (коек на 10 000):")
    f = pd.DataFrame(rows, columns=cols)
    f = f[(f["Год"] == 2026) & f["Тип территории"].isin(["Город", "Удмуртия"])]
    print(f.pivot(index="Территория", columns="Показатель", values="Значение").round(1).to_string())
