"""Панель шкалы О (как в диссертации) и цели; отсечка по scope.

Строка панели = (дата t, бумага). Цели считаются ПОСЛЕ отсечки по дате, поэтому в scope `dev`
ни одно значение даты >= 2022 не попадает ни в признаки, ни в цели, ни в даты целей.
Окна — в строках бумаги (торговых днях данной бумаги), как в коде диссертации.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FEATURES_DISS = ROOT / "moex_volatility/data/features/features_all.parquet"
FEATURES_PIT_V3 = ROOT / "data/regen/features_pit_v3.parquet"
CONFIG = ROOT / "moex_volatility/data/prepared/config.json"

CUT = {"dev": pd.Timestamp("2021-12-31"), "full": pd.Timestamp("2026-02-27")}
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR",
           "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
HORIZONS = (1, 5, 22)
JUMP_COLS = ["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]
HARJ_DM1 = ["rv_d", "rv_w", "rv_m"] + JUMP_COLS  # rv_d = RV дня t-1 (как в диссертации)
HARJ_D0 = ["rv_d0", "rv_w0", "rv_m0"] + JUMP_COLS  # rv_d0 = RV дня t; окна 5 и 22 кончаются днём t


MEDIAN_TRAIN_END = pd.Timestamp("2017-12-31")  # обучающая часть медиан в 00_prepare_data.py
# 23 собственных признака диссертации (T2/C1_CARD.md, строка «признаки»): остальные 211 — внешние
OWN_FEATURES = ("rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv",
                "jump", "rskew", "rkurt", "rv_annualized", "bv_annualized", "jump_annualized",
                "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22")
DAYS_SINCE = ["cpi_ru_days_since_upd", "cpi_us_days_since_upd", "unemp_us_days_since_upd", "m2_ru_days_since_upd",
              "pmi_ru_days_since_upd", "key_rate_cbr_days_since_upd", "fed_rate_days_since_upd",
              "si_fut_days_since_upd"]


class ScopeError(Exception):
    """Панель содержит данные за пределами отсечки scope."""


def feature_cols() -> list[str]:
    """Список 234 признаков бустингов из config.json диссертации (порядок файла)."""
    cols = json.loads(CONFIG.read_text())["feature_cols"]
    if len(cols) != 234:
        raise ValueError(f"в config.json {len(cols)} признаков, ожидалось 234")
    return cols


def feature_names(features: str = "diss", days_since: bool = False) -> list[str]:
    """Имена признаков в панели: 234; для 'pit_v3' столбец `rv` заменён на `rv_pit`; days_since=True — плюс 8 `*_days_since_upd`."""
    names = [("rv_pit" if (c == "rv" and features == "pit_v3") else c) for c in feature_cols()]
    return names + (DAYS_SINCE if days_since else [])


def assert_scope(panel: pd.DataFrame, scope: str) -> None:
    """Бросает ScopeError, если есть дата > отсечки или непустая дата цели t⁺ > отсечки."""
    cut = CUT[scope]
    if panel["date"].max() > cut:
        raise ScopeError(f"scope {scope}: дата {panel['date'].max().date()} > {cut.date()}")
    for h in HORIZONS:
        tp = panel[f"tp{h}"].dropna()
        if len(tp) and tp.max() > cut:
            raise ScopeError(f"scope {scope}: t⁺ (h={h}) {tp.max().date()} > {cut.date()}")


def _add_targets(g: pd.DataFrame) -> pd.DataFrame:
    """Добавляет rv_d0/rv_w0/rv_m0 и цели y{h} (RV дня t+h), yc{h} (среднее RV за [t+1, t+h]), tp{h} (дата t+h)."""
    by = g.groupby("ticker", sort=False)
    g["rv_d0"] = g["rv"]
    g["rv_w0"] = by["rv"].transform(lambda s: s.rolling(5).mean())
    g["rv_m0"] = by["rv"].transform(lambda s: s.rolling(22).mean())
    for h in HORIZONS:
        g[f"y{h}"] = by["rv"].shift(-h)
        g[f"yc{h}"] = by["rv"].transform(lambda s, h=h: s.rolling(h).mean().shift(-h))
        g[f"tp{h}"] = by["date"].shift(-h)
    return g


def _median_fill(df: pd.DataFrame, cols: list[str]) -> None:
    """Заполнение NaN медианой обучающей части (даты <= 2017-12-31, ВСЕ бумаги файла) как в 00_prepare_data.py:69–78.

    Медиана нечисловая (все NaN) → 0.0. `rv` (источник целей) не заполняется. Изменяет df на месте.
    """
    train = df[df["date"] <= MEDIAN_TRAIN_END]
    for c in cols:
        if c == "rv":
            continue
        m = train[c].median()
        df[c] = df[c].fillna(float(m) if pd.notna(m) else 0.0)


def load(scope: str, features: str = "diss", fill: str | None = None, days_since: bool = False) -> pd.DataFrame:
    """Панель шкалы О. scope: 'dev' (даты <= 2021-12-31) или 'full' (<= 2026-02-27); иное — ValueError.

    features: 'diss' — features_all.parquet (как у моделей диссертации); 'pit_v3' — PIT-матрица целиком;
    'mix' — 23 собственных признака диссертации (OWN_FEATURES) из features_all + 211 внешних из features_pit_v3.
    Факт `rv` и все цели — ВСЕГДА RV диссертации (features_all): в features_pit_v3 RV пересчитан (с 2021 года
    отличается у ~21 тыс. строк), поэтому в 'pit_v3' RV-признак лежит в столбце `rv_pit` (см. feature_names).
    Родные NaN остаются NaN. fill='median' — только при features='diss' (воспроизведение, режим wf `diss`):
    медиана обучающей части как в диссертации, затем NaN → медиана; иначе ValueError.
    days_since=True добавляет 8 столбцов `*_days_since_upd` (DAYS_SINCE) из features_pit_v3 (только pit_v3 и mix).
    Возвращает строки 17 бумаг, отсортированные по (ticker, date); столбцы: date, ticker, rv, rv_d0, rv_w0, rv_m0,
    234 признака (+8 при days_since), y{h}, yc{h}, tp{h} (h = 1, 5, 22). Цель NaN на последних h строках бумаги в отсечке.
    """
    if scope not in CUT:
        raise ValueError(f"неизвестный scope {scope!r}")
    if features not in ("diss", "pit_v3", "mix"):
        raise ValueError(f"неизвестный набор признаков {features!r}")
    if fill not in (None, "median"):
        raise ValueError(f"неизвестное заполнение {fill!r}")
    if fill and features != "diss":
        raise ValueError("fill='median' только для features='diss' (режим воспроизведения)")
    if days_since and features == "diss":
        raise ValueError("days_since: столбцов нет в features_all (нужен pit_v3 или mix)")
    fcols = feature_cols()
    cols = ["date", "ticker", "rv"] + [c for c in fcols if c != "rv"]
    df = pd.read_parquet(FEATURES_DISS, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    if fill:
        _median_fill(df, fcols)
    if features in ("pit_v3", "mix"):
        take = cols if features == "pit_v3" else ["date", "ticker"] + [c for c in fcols if c not in OWN_FEATURES]
        pit = pd.read_parquet(FEATURES_PIT_V3, columns=take + (DAYS_SINCE if days_since else []))
        pit["date"] = pd.to_datetime(pit["date"])
        base = ["date", "ticker", "rv"] if features == "pit_v3" else None
        if features == "pit_v3":
            pit = pit.rename(columns={"rv": "rv_pit"})
        n = len(df)
        df = (df[base] if base else df[["date", "ticker"] + [c for c in fcols if c in OWN_FEATURES]]).merge(
            pit, on=["date", "ticker"], how="inner", validate="one_to_one")
        if len(df) != n:
            raise ValueError("features_pit_v3 и features_all не совпадают по ключам")
    df = df[(df["date"] <= CUT[scope]) & df["ticker"].isin(TICKERS)]
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df = _add_targets(df)
    assert_scope(df, scope)
    return df


def pairs(panel: pd.DataFrame, h: int, scale: str = "O") -> pd.DataFrame:
    """Пары (признаки на t, цель) для горизонта h: столбцы y (цель) и tp (дата цели t⁺) + все столбцы панели.

    scale 'O' — y = RV дня t+h; 'C' (Ц) — y = среднее RV за [t+1, t+h]. Строки без цели отброшены.
    """
    ycol = {"O": f"y{h}", "C": f"yc{h}"}[scale]
    out = panel[panel[ycol].notna()].copy()
    out["y"] = out[ycol]
    out["tp"] = out[f"tp{h}"]
    return out
