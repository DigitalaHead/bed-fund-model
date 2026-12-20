"""Этап 2. Модель потребности в круглосуточных койках.

Идея модели:
    койко-дни на 1000 нас. = госпитализации на 1000 нас. × средняя длительность пребывания
    потребность в койках на 10 000 нас. = койко-дни на 1000 нас. × 10 / нормативная занятость койки (дней в году)

Потребность сравнивается с фактической обеспеченностью койками (на 10 000 населения).
Численность населения для расчёта не нужна: всё считается на душу населения.
"""
from pathlib import Path
import pandas as pd
from load_data import load_data, get_series

# ДОПУЩЕНИЕ: нормативная занятость койки, дней в году.
# Значение нужно подтвердить у врача или Сергея Борисовича (какой норматив брать).
NORM_DAYS = 330

SECTION_WORK = "Показатели работы стационарных коек"
EXCLUDE = ["Республиканские учреждения", "Приволжский ФО", "Российская Федерация"]


def build_need_table(df, norm_days=NORM_DAYS):
    """Таблица «территория × год» с фактом, потребностью и разницей."""
    hosp = get_series(df, "Случаев госпитализации на 1000 нас.")
    stay = get_series(df, "Среднее пребывание больного на койке", SECTION_WORK)
    days = get_series(df, "Число дней работы койки в году", SECTION_WORK)
    fact = get_series(df, "Круглосуточные койки на 10 000 нас.")

    bed_days = hosp * stay                    # койко-дни на 1000 нас.
    need = bed_days * 10 / norm_days          # потребность, коек на 10 000 нас.

    def long(table, name):
        return table.stack().rename(name)

    out = pd.concat(
        [
            long(hosp, "Госпитализации на 1000"),
            long(stay, "Среднее пребывание, дней"),
            long(days, "Дней работы койки в году"),
            long(fact, "Факт, коек на 10 000"),
            long(need, "Потребность, коек на 10 000"),
        ],
        axis=1,
    ).reset_index()
    out["Разница (факт − потребность)"] = out["Факт, коек на 10 000"] - out["Потребность, коек на 10 000"]
    out["Занятость факт / норматив"] = out["Дней работы койки в году"] / norm_days

    types = df[["Территория", "Тип территории"]].drop_duplicates().set_index("Территория")["Тип территории"]
    out.insert(1, "Тип территории", out["Территория"].map(types))
    out = out[~out["Территория"].isin(EXCLUDE)]
    return out.sort_values(["Год", "Тип территории", "Территория"]).reset_index(drop=True)


if __name__ == "__main__":
    data = load_data()
    table = build_need_table(data)

    out_dir = Path(__file__).resolve().parent.parent / "output"
    out_dir.mkdir(exist_ok=True)
    table.to_csv(out_dir / "need_table.csv", index=False, encoding="utf-8-sig")
    print(f"Норматив занятости койки: {NORM_DAYS} дней в году (допущение)")
    print(f"Таблица сохранена: {out_dir / 'need_table.csv'} ({len(table)} строк)\n")

    cols = ["Территория", "Факт, коек на 10 000", "Потребность, коек на 10 000", "Разница (факт − потребность)"]
    for year in (2019, 2023):
        part = table[(table["Год"] == year) & table["Тип территории"].isin(["Город", "Удмуртия"])]
        print(f"=== {year} год, города и республика ===")
        print(part[cols].round(1).to_string(index=False))
        print()
    avg = table[table["Тип территории"].isin(["Город", "Район"])].groupby(["Год", "Тип территории"])["Разница (факт − потребность)"].mean().unstack()
    print("Средняя разница (факт − потребность), коек на 10 000, по городам и районам:")
    print(avg.round(1).to_string())
