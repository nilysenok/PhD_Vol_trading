"""Расчёт сравнения LightGBM с HAR-J: пересечение ключей, сверка факта RV, М17, DM, счёт лет и бумаг.

Одно определение на отчёт (Д7): М17 — `common.m17`; потеря QLIKE шкалы О — `common.evalq`; DM — `stat.core.dm_m17`
(ряд D_t по М17, Ньюи–Уэст–Бартлетт, лаг h − 1 + ⌈4·(T/100)^(2/9)⌉, поправка HLN, t Стьюдента T − 1, односторонний «LightGBM лучше»
и двусторонний p; тот же расчёт, что в STAT/R11_ZNACH). Знак: a — LightGBM, b — HAR-J; разница % = 100·(a/b − 1), минус — LightGBM точнее.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..common import evalq, m17
from ..stat import core as dmcore
from . import spec
from .spec import SravError


def _key_index(d: pd.DataFrame) -> pd.MultiIndex:
    d = d[d["rv"] > 0]
    return pd.MultiIndex.from_frame(d[["date", "ticker"]])


def common_keys(frames: list) -> pd.MultiIndex:
    """Пересечение ключей (date, ticker) со строками rv > 0 у всех кадров (зёрна LightGBM и HAR-J)."""
    idx = None
    for d in frames:
        idx = _key_index(d) if idx is None else idx.intersection(_key_index(d))
    return idx


def cut(d: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    d = d[d["rv"] > 0].set_index(["date", "ticker"])
    return d[d.index.isin(keys)].reset_index()[["date", "ticker", "rv", "f"]]


def fact_diff(frames: list, harj: pd.DataFrame, keys: pd.MultiIndex) -> tuple[float, float]:
    """max |Δ RV| абсолютный и относительный (к RV HAR-J) на пересечении, по всем зёрнам LightGBM."""
    h = cut(harj, keys).set_index(["date", "ticker"])["rv"].sort_index()
    mx_abs = mx_rel = 0.0
    for d in frames:
        a = cut(d, keys).set_index(["date", "ticker"])["rv"].sort_index()
        if not a.index.equals(h.index):
            raise SravError("ключи пересечения у рядов не совпали")
        diff = (a - h).abs()
        mx_abs, mx_rel = max(mx_abs, float(diff.max())), max(mx_rel, float((diff / h).max()))
    return mx_abs, mx_rel


def pair_L(frames: list, harj: pd.DataFrame, keys: pd.MultiIndex | None = None) -> pd.DataFrame:
    """Таблица потерь пары на пересечении ключей: a — среднее потерь зёрен LightGBM, b — HAR-J (date, ticker, rv, year, a, b)."""
    keys = common_keys(frames + [harj]) if keys is None else keys
    fr = {f"a{i}": cut(d, keys) for i, d in enumerate(frames)} | {"b": cut(harj, keys)}
    L = evalq.align(fr)
    L["a"] = L[[f"a{i}" for i in range(len(frames))]].mean(axis=1)
    return L[["date", "ticker", "rv", "year", "a", "b"]]


def own_m17(frames: list) -> float:
    """М17 full (2017–2025) ряда на его собственных строках (rv > 0); зёрна — среднее потерь."""
    L = evalq.align({f"s{i}": d for i, d in enumerate(frames)})
    L["a"] = L[[f"s{i}" for i in range(len(frames))]].mean(axis=1)
    return float(m17.m17(m17.per_ticker(L, ["a"], spec.WINDOWS["full"]))["a"])


def window_row(L: pd.DataFrame, years: tuple, h: int) -> dict:
    """Показатели окна: М17 обоих, разница %, p DM (два), лет и бумаг, где LightGBM точнее."""
    Lw = L[L["year"].isin(list(years))].reset_index(drop=True)
    if sorted(Lw["year"].unique()) != sorted(years):
        raise SravError(f"в окне нет строк за все годы {years}: {sorted(Lw['year'].unique())}")
    with np.errstate(all="ignore"):  # ложные флаги FP от BLAS Accelerate в `@`; значения сверены с независимым расчётом (тест)
        r = dmcore.dm_m17([], [], h, L=Lw)
    yr, _ = m17.m17_by_year(Lw, ["a", "b"], list(years))
    tk = m17.per_ticker(Lw, ["a", "b"], list(years))
    p2 = float(2 * sps.t.sf(abs(r["dm_hln"]), r["T"] - 1)) if np.isfinite(r["dm_hln"]) else 1.0
    return {"n_rows": int(len(Lw)), "T": r["T"], "lag": r["lag"], "m17_lgbm": r["m17_a"], "m17_harj": r["m17_b"],
            "diff_pct": 100.0 * (r["m17_a"] / r["m17_b"] - 1.0), "dm_hln": r["dm_hln"], "p1": r["p1"], "p2": p2,
            "years_better": int((yr["a"] < yr["b"]).sum()), "years_total": len(years),
            "tickers_better": int((tk["a"] < tk["b"]).sum()), "tickers_total": int(len(tk))}


def compare(frames: list, harj: pd.DataFrame, h: int) -> tuple[list, dict]:
    """(строки трёх окон, сверка) одной версии. Факт RV расходится больше допуска — SravError до расчёта."""
    keys = common_keys(frames + [harj])
    mx_abs, mx_rel = fact_diff(frames, harj, keys)
    if mx_abs > spec.TOL_FACT or mx_rel > spec.TOL_FACT:
        raise SravError(f"факт RV расходится: max |Δ| {mx_abs:.3e}, относительно {mx_rel:.3e} > {spec.TOL_FACT:g}")
    L = pair_L(frames, harj, keys)
    rows = [window_row(L, yrs, h) | {"window": w} for w, yrs in spec.ALL_WINDOWS.items()]
    sv = {"rows_lgbm": len(frames[0]), "rows_lgbm_pos": int((frames[0]["rv"] > 0).sum()), "rows_harj": len(harj),
          "rows_harj_pos": int((harj["rv"] > 0).sum()), "rows_common": len(keys), "max_abs_drv": mx_abs, "max_rel_drv": mx_rel}
    return rows, sv
