"""Р5-T4C5: события отсечки (свод Д8), дата гэпа и поправка K1 (карточка C5_CARD_h1.md, разд. 3, S1).

Событие — строка свода `docs/issledovaniya/div_sverka_svod.csv` с godna_korr = 1 и dps_rub > 0 (негодные — классы № 77, 78 — не входят).
Дата гэпа — первый торговый день после `last_cum` (T+2 до `dividendy.T1_OT`, далее T+1): то же правило, что `fastbt.dividendy.last_cum`/`gap_divs` (тест сверяет).
Календарь `cal` — отсортированные даты сессий панели (`datetime64[ns]`).
K1: на строке (d, бумага, t⁺ = дата гэпа) при announce_pit ≤ d: g = ln(1 − ΣDPS/P_d), F = F⁰ + g² (уровни; ln F = ln(F⁰ + g²)); P_d — закрытие дня d (не t⁺).
Плацебо K1p — событие сдвинуто на +10 сессий своей бумаги (величина g² та же); перестановка K1 для к2 — событие в случайный день того же года той же бумаги.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fastbt import dividendy

SVOD, T1_OT, SHIFT_P = dividendy.SVOD, pd.Timestamp(dividendy.T1_OT), 10


def load_svod(path=SVOD) -> pd.DataFrame:
    """Годные события: ticker, record_date, dps, announce_pit (без пропусков)."""
    s = pd.read_csv(path, parse_dates=["record_date", "announce_pit"])
    s = s[(s["godna_korr"].astype(int) == 1) & (s["dps_rub"] > 0) & s["announce_pit"].notna()]
    return s.rename(columns={"dps_rub": "dps"})[["ticker", "record_date", "dps", "announce_pit"]].reset_index(drop=True)


def gap_date(record: pd.Timestamp, cal: np.ndarray) -> pd.Timestamp:
    """Первый торговый день после last_cum; NaT, если реестр вне календаря (раньше начала или позже конца)."""
    rec = np.datetime64(record)
    i = int(np.searchsorted(cal, rec, side="right")) - 1
    lag = 1 if record >= T1_OT else 2
    if i < lag or record > pd.Timestamp(cal[-1]) or i - lag + 1 >= len(cal):
        return pd.NaT
    return pd.Timestamp(cal[i - lag + 1])


def with_gap(ev: pd.DataFrame, cal: np.ndarray) -> pd.DataFrame:
    out = ev.assign(gap=[gap_date(r, cal) for r in ev["record_date"]])
    return out[out["gap"].notna()].reset_index(drop=True)


def shift_sessions(ev: pd.DataFrame, cal_t: dict, k: int) -> pd.DataFrame:
    """Событие на k сессий своей бумаги вперёд (плацебо K1p); за концом ряда бумаги — событие отброшено. Дата объявления сдвигается на тот же интервал."""
    rows = []
    for r in ev.itertuples(index=False):
        c = cal_t[r.ticker]
        j = int(np.searchsorted(c, np.datetime64(r.gap)))
        if j + k < len(c) and c[j] == np.datetime64(r.gap):
            d = pd.Timestamp(c[j + k]) - r.gap
            rows.append((r.ticker, r.record_date, r.dps, r.announce_pit + d, pd.Timestamp(c[j + k])))
    return pd.DataFrame(rows, columns=ev.columns)


def permute_in_year(ev: pd.DataFrame, cal_t: dict, seed: int) -> pd.DataFrame:
    """Событие — в случайный день того же календарного года той же бумаги (дата объявления — с тем же сдвигом); seed 1…19, без `np.roll`."""
    rng, rows = np.random.default_rng(seed), []
    for r in ev.itertuples(index=False):
        c = cal_t[r.ticker]
        yr = c[pd.DatetimeIndex(c).year == r.gap.year]
        if len(yr) == 0:
            continue
        g2 = pd.Timestamp(yr[int(rng.integers(len(yr)))])
        rows.append((r.ticker, r.record_date, r.dps, r.announce_pit + (g2 - r.gap), g2))
    return pd.DataFrame(rows, columns=ev.columns)


def g2_rows(fr: pd.DataFrame, ev: pd.DataFrame, close: pd.DataFrame) -> np.ndarray:
    """g² по строкам кадра (0 — поправки нет): события с gap == t⁺ строки и announce_pit ≤ d; P_d — закрытие даты d строки бумаги."""
    f = fr[["date", "ticker", "tp"]].reset_index(drop=True).assign(i=np.arange(len(fr)))
    m = f.merge(ev, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    m = m[m["announce_pit"] <= m["date"]]
    s = m.groupby("i").agg(dps=("dps", "sum"), date=("date", "first"), ticker=("ticker", "first")).reset_index()
    s = s.merge(close.rename(columns={"close": "p"}), on=["ticker", "date"], how="left")
    x = s["dps"].to_numpy(float) / s["p"].to_numpy(float)
    g2 = np.where(np.isfinite(x) & (x < 1.0), np.log1p(-np.where(np.isfinite(x) & (x < 1.0), x, 0.0)) ** 2, 0.0)
    out = np.zeros(len(fr))
    out[s["i"].to_numpy(int)] = g2
    return out


def apply_k1(lf: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """ln F = ln(F⁰ + g²): поправка в уровнях (мутант № 4 — g² к ln F — не проходит тест)."""
    return np.log(np.exp(lf) + g2)
