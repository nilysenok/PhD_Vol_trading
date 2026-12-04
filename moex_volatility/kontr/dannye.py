"""Загрузка цен и граница дат (K1). Данные с датой >= 2026-03-02 не читаются и не используются.

Граница применяется сразу после чтения любого файла цен, функцией `obrezat_granitsu`.
"""
from pathlib import Path

import pandas as pd

GRANITSA = pd.Timestamp("2026-03-02")      # строго раньше этой даты
OCENKA_START = pd.Timestamp("2022-01-03")
OCENKA_KONEC = pd.Timestamp("2025-12-30")
GODA = [2022, 2023, 2024, 2025]
CENY_SHA256 = "5453fb8f15b96ffbf7ecb4944db659161f29caef521fb15263a474e9168ca400"

KOREN = Path(__file__).resolve().parents[2]
DATA = KOREN / "moex_volatility" / "results" / "final" / "strategies"
CENY = DATA / "data" / "ohlcv_daily_full.parquet"


def obrezat_granitsu(df, kolonka="date"):
    """Оставить строки с датой < 2026-03-02."""
    d = pd.to_datetime(df[kolonka])
    return df[d < GRANITSA].reset_index(drop=True)


def zagruzit_ceny(path=None):
    """Прочитать цены и сразу обрезать по границе дат."""
    df = pd.read_parquet(Path(path) if path else CENY)
    df["date"] = pd.to_datetime(df["date"])
    df = obrezat_granitsu(df)
    assert df["date"].max() < GRANITSA
    return df
