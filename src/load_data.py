"""Этап 1. Загрузка таблицы с данными и первичная проверка."""
from pathlib import Path
import pandas as pd

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "Коечный_фонд_Удмуртия_2017-2023.xlsx"


def load_data(path=DATA_FILE):
    """Читает лист «Данные» и возвращает таблицу в «длинном» формате."""
    df = pd.read_excel(path, sheet_name="Данные")
    df["Год"] = df["Год"].astype(int)
    return df


def get_series(df, indicator, section=None):
    """Таблица «территория × год» для одного показателя."""
    part = df[df["Показатель"] == indicator]
    if section is not None:
        part = part[part["Раздел"] == section]
    return part.pivot_table(index="Территория", columns="Год", values="Значение", aggfunc="first")


def summary(df):
    print(f"Строк: {len(df)}")
    print(f"Годы: {df['Год'].min()}–{df['Год'].max()}")
    print(f"Территорий: {df['Территория'].nunique()}")
    print(f"Показателей: {df['Показатель'].nunique()}")
    print()
    print("Строк по разделам:")
    print(df.groupby("Раздел").size().to_string())
    print()
    empty = df["Значение"].isna().mean()
    print(f"Доля пустых значений: {empty:.1%}")


if __name__ == "__main__":
    data = load_data()
    summary(data)
    print()
    print("Обеспеченность круглосуточными койками на 10 000 населения:")
    print(get_series(data, "Круглосуточные койки на 10 000 нас.").round(1).to_string())
