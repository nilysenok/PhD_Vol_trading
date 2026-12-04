"""Лист H22, П4: бутстрап М17 (доля выборок с М17* ≥ цели). Основной — стационарный по датам `stat/boot` (seed 2811, B = 9999, блок 44).

Справочно: блоки 22 и 126, бутстрап по годам (9 лет с возвращением) и по бумагам (17 с возвращением). Каждая схема — свой генератор с тем же seed;
два прогона дают побитно один результат. Условие листа: доля ≤ 10 %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stat import boot
from .h22_core import GOAL

SEED, B_MAIN, BLOCK_MAIN = boot.SEED, boot.B_MAIN, boot.mean_block(22)  # 2811, 9999, 44
BLOCKS_REF = (22, 126)
MAX_SHARE = 0.10  # условие П4: доля ≤ 10 %
CHUNK = 500


def draws(L: pd.DataFrame, block: int, B: int = B_MAIN, seed: int = SEED):
    """Пачки выборок по датам: (W, A, P, dates). W[i, t] — сколько раз дата t вошла в выборку i; A, P — потери и маска наличия (дата × бумага)."""
    A, _, P, _ = boot.wide(L.assign(b=L["a"]))
    T, rng = len(A), np.random.default_rng(seed)
    dts = np.sort(L["date"].unique())
    for s in range(0, B, CHUNK):
        idx = boot.stationary_indices(T, block, min(CHUNK, B - s), rng)
        yield np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float), A, P, dts


def m17_star(W: np.ndarray, A: np.ndarray, P: np.ndarray) -> np.ndarray:
    """М17* каждой выборки пачки: средняя потеря каждой бумаги по выбранным датам (с кратностью), затем среднее по бумагам."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((W @ A) / (W @ P)).mean(axis=1)


def dates(L: pd.DataFrame, block: int, B: int = B_MAIN, seed: int = SEED) -> np.ndarray:
    """М17* по B выборкам: стационарный блочный бутстрап по датам (бумаги даты входят вместе), средняя потеря бумаги по выбранным датам, среднее по 17."""
    return np.concatenate([m17_star(W, A, P) for W, A, P, _ in draws(L, block, B, seed)])


def dates_with_count(L: pd.DataFrame, day, block: int, B: int = B_MAIN, seed: int = SEED) -> tuple:
    """(М17* как у `dates`, сколько раз дата `day` вошла в каждую выборку); тот же поток выборок, что у `dates` — x побитно совпадает."""
    x, k = [], []
    for W, A, P, dts in draws(L, block, B, seed):
        j = int(np.searchsorted(dts, np.datetime64(day)))
        if j >= len(dts) or dts[j] != np.datetime64(day):
            raise KeyError(f"даты {day} нет в таблице")
        x.append(m17_star(W, A, P))
        k.append(W[:, j])
    return np.concatenate(x), np.concatenate(k).astype(int)


def years(L: pd.DataFrame, B: int = B_MAIN, seed: int = SEED) -> np.ndarray:
    """М17* по B выборкам: годы (по дате прогноза) с возвращением, строки года берутся целиком; затем средняя потеря бумаги и среднее по бумагам."""
    S = L.pivot_table(index="ticker", columns="year", values="a", aggfunc="sum", fill_value=0.0)
    N = L.pivot_table(index="ticker", columns="year", values="a", aggfunc="size", fill_value=0).to_numpy(float)
    ny = S.shape[1]
    idx = np.random.default_rng(seed).integers(0, ny, size=(B, ny))
    W = np.stack([np.bincount(r, minlength=ny) for r in idx]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((W @ S.to_numpy(float).T) / (W @ N.T)).mean(axis=1)


def tickers(q: pd.Series, B: int = B_MAIN, seed: int = SEED) -> np.ndarray:
    """М17* по B выборкам: 17 бумаг с возвращением (средние потери бумаг `q`), среднее по выборке."""
    idx = np.random.default_rng(seed).integers(0, len(q), size=(B, len(q)))
    return q.to_numpy(float)[idx].mean(axis=1)


def share_ge(x: np.ndarray, goal: float = GOAL) -> float:
    """Доля выборок с М17* ≥ цели (граница включительно); нечисловые выборки в числитель не входят, знаменатель — все B."""
    return float(np.count_nonzero(x >= goal)) / len(x)


def summary(x: np.ndarray, goal: float = GOAL) -> dict:
    """Доля ≥ цели, число нечисловых выборок, процентили 5 / 50 / 95 и среднее по числовым выборкам."""
    ok = x[np.isfinite(x)]
    return {"B": len(x), "share_ge": share_ge(x, goal), "n_invalid": int(len(x) - len(ok)), "p05": float(np.percentile(ok, 5)),
            "p50": float(np.percentile(ok, 50)), "p95": float(np.percentile(ok, 95)), "mean": float(ok.mean())}


def all_schemes(L: pd.DataFrame, q: pd.Series, main_only: bool = False, B: int = B_MAIN) -> list:
    """Строки П4: (схема, блок, словарь `summary`). main_only — только основная схема (окна справочного П7)."""
    out = [("даты, блок 44 (основная)", BLOCK_MAIN, summary(dates(L, BLOCK_MAIN, B)))]
    if main_only:
        return out
    out += [(f"даты, блок {b}", b, summary(dates(L, b, B))) for b in BLOCKS_REF]
    out += [("годы с возвращением", 0, summary(years(L, B))), ("бумаги с возвращением", 0, summary(tickers(q, B)))]
    return out
