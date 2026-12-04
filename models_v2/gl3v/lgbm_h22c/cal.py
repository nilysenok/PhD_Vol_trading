"""Календарь даты цели (H22-9): тип дня t⁺ = d + 22 сессии по календарю, ВИДИМОМУ на день d (known_from / known_to, класс № 94), и PIT-коэффициенты категорий.

Видимость: версия строки календаря видна на d, если known_from ≤ d и (known_to пусто или d ≤ known_to). В `torgovye_dni_moex.csv` поля known_from нет:
по правилу проекта («не видна → 1 января», `data/calendar/calendar_sources.csv`) день торгов года Y виден с 1 января года Y. День t⁺ вне видимого календаря
(год ещё не виден или календарь не достаёт до d + 22) — категория «неизвестна», поправка 0 (без подстановок, Д4). Фактическая дата цели из панели здесь не используется.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load

H = 22
CATS = ("expm", "expq", "sat", "wd0", "wd1", "wd2", "wd3", "wd4")  # месячная и квартальная экспирация; суббота; день недели (порядок по алфавиту — как у перестановки диагностики)
SAT, EXPQ, EXPM = 2, 1, 0
MINC = 3  # меньше трёх прошлых дат категории — коэффициент 0
PERM_SEED = 0  # контроль «переставленные категории»
DAYS, EXPS = "data/calendar/torgovye_dni_moex.csv", "data/calendar/expirations.csv"


def read_calendar(root, log: list | None = None) -> tuple:
    """(дни торгов [date, known_from], экспирации [date, known_from, known_to]); строки позже 31.12.2021 при чтении отсекаются."""
    d = pd.read_csv(load.src(root, DAYS, log), parse_dates=["date"])
    d = d[d["date"] <= load.CUT].reset_index(drop=True)
    d["known_from"] = pd.to_datetime(d["date"].dt.year.astype(str) + "-01-01")
    e = pd.read_csv(load.src(root, EXPS, log), parse_dates=["date", "known_from", "known_to"])
    return d, e[e["date"] <= load.CUT].reset_index(drop=True)


def visible(frame: pd.DataFrame, d) -> pd.DataFrame:
    """Строки календаря, видимые на день d."""
    m = frame["known_from"] <= d
    if "known_to" in frame.columns:
        m &= frame["known_to"].isna() | (frame["known_to"] >= d)
    return frame[m]


def category(dates: pd.DatetimeIndex, exp_dates) -> np.ndarray:
    """Номера категорий CATS: суббота / воскресенье → sat (SAT); дата из видимых квартальных экспираций → expq; прочий третий четверг (дни 15…21) → expm; иначе день недели."""
    dow = np.asarray(dates.dayofweek)
    third = (dow == 3) & (np.asarray(dates.day) >= 15) & (np.asarray(dates.day) <= 21)
    q = np.asarray(dates.isin(exp_dates))
    return np.where(dow >= 5, SAT, np.where(q, EXPQ, np.where(third, EXPM, 3 + np.minimum(dow, 4)))).astype(int)


def target_dates(days: pd.DataFrame, dates_u: np.ndarray) -> pd.DatetimeIndex:
    """t⁺ каждой даты d = d + 22 сессии по календарю, видимому на d; NaT — d нет в видимом календаре или он не достаёт до d + 22."""
    out = []
    for d in pd.DatetimeIndex(dates_u):
        vis = visible(days, d)["date"].to_numpy()
        i = int(np.searchsorted(vis, d.to_datetime64()))
        out.append(pd.Timestamp(vis[i + H]) if i < len(vis) and vis[i] == d.to_datetime64() and i + H < len(vis) else pd.NaT)
    return pd.DatetimeIndex(out)


def coef_matrix(X: pd.DataFrame, exp: pd.DataFrame, dates_u: np.ndarray) -> np.ndarray:
    """Матрица (даты d × категории): c = среднее dev в прошлых рыночных датах категории минус среднее по всем датам — только даты j ≤ d, расширяющееся окно;
    меньше трёх дат категории — 0. Категория прошлой даты — по экспирациям, видимым на d."""
    xi, dev = X.index.to_numpy("datetime64[ns]"), X["dev"].to_numpy()
    fin, cache, M = np.isfinite(dev), {}, np.zeros((len(dates_u), len(CATS)))
    for r, d in enumerate(pd.DatetimeIndex(dates_u)):
        e = visible(exp, d)["date"]
        key = tuple(e.to_numpy("datetime64[ns]").astype("int64"))
        if key not in cache:
            cache[key] = category(X.index, e)
        pos = int(np.searchsorted(xi, d.to_datetime64(), side="right"))
        ok = fin[:pos]
        cnt = np.bincount(cache[key][:pos][ok], minlength=len(CATS))
        s = np.bincount(cache[key][:pos][ok], weights=dev[:pos][ok], minlength=len(CATS))
        if ok.any():
            M[r] = np.where(cnt >= MINC, s / np.maximum(cnt, 1) - dev[:pos][ok].mean(), 0.0)
    return M


def target_cats(days: pd.DataFrame, exp: pd.DataFrame, dates_u: np.ndarray) -> np.ndarray:
    """Номер категории t⁺ каждой даты d по календарю, видимому на d; −1 — неизвестна."""
    t, out = target_dates(days, dates_u), np.full(len(dates_u), -1)
    for r, d in enumerate(pd.DatetimeIndex(dates_u)):
        if pd.notna(t[r]):
            out[r] = int(category(pd.DatetimeIndex([t[r]]), visible(exp, d)["date"])[0])
    return out


def coef_by_date(M: np.ndarray, tcat: np.ndarray, perm: np.ndarray | None = None) -> np.ndarray:
    """Коэффициент даты: M[d, категория t⁺]; категория неизвестна — 0. perm — контроль: категория заменена перестановкой."""
    c = tcat if perm is None else np.where(tcat >= 0, np.asarray(perm)[np.maximum(tcat, 0)], -1)
    return np.where(c >= 0, M[np.arange(len(M)), np.maximum(c, 0)], 0.0)


def permutation() -> np.ndarray:
    """Контроль: перестановка категорий зерном 0."""
    return np.random.default_rng(PERM_SEED).permutation(len(CATS))
