"""Расчёт ступеней на кадре окна (функции `lgbm_h22a` без изменений), М17 окна и сверка с проверенными dev-рядами."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.lgbm_h22a import layers as Ly, stages
from models_v2.gl3v.lgbm_h22f import window as W

YEARS_FULL = tuple(range(2017, 2026))
YEARS_DEV = tuple(range(2017, 2022))


def stages_of(D: pd.DataFrame) -> dict:
    """S1 пол, S2 срез, S3 срез → пол над F3 кадра; параметры PIT — на самом ряде F3 (`Ly.three_stages`)."""
    C = stages.Ctx(D)
    return Ly.three_stages(C.pr, C.dt, D["f3"].to_numpy(), C.la, C.g)


def m17_of(D: pd.DataFrame, f: np.ndarray, years=YEARS_FULL) -> float:
    """М17: QLIKE бумаги за строки лет `years` (шкала О, `common.evalq.qlike`), затем среднее по 17 бумагам (`common.m17`)."""
    L = evalq.align({"a": D[["date", "ticker", "rv"]].assign(f=np.asarray(f, float))})
    return float(m17.m17(m17.per_ticker(L, ["a"], list(years)))["a"])


def passed(m17_full: float) -> bool:
    """Ворота цели: М17 full ≤ цели (ровно цель — пройдены)."""
    return bool(m17_full <= W.GOAL)


def dev_diff(D: pd.DataFrame, f: np.ndarray, ref: pd.DataFrame, same_keys: bool) -> tuple:
    """(max |Δ ln F|, побитно ли равны) нашего ряда f против проверенного dev-ряда ref на ключах ref.

    Ключ ref, которого нет в D, — расхождение (inf). same_keys: наборы ключей обязаны совпасть целиком (dev-прогон)."""
    pos = pd.MultiIndex.from_frame(D[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(ref[["date", "ticker"]]))
    if (pos < 0).any() or (same_keys and len(D) != len(ref)):
        return float("inf"), False
    a, b = np.asarray(f, float)[pos], ref["f"].to_numpy(float)
    return float(np.abs(np.log(a) - np.log(b)).max()), bool(np.array_equal(a, b))


def dev_rows(D: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Маска строк кадра, чьи ключи есть в проверенном dev-ряду (dev-часть полного прогона)."""
    return pd.MultiIndex.from_frame(D[["date", "ticker"]]).isin(pd.MultiIndex.from_frame(ref[["date", "ticker"]]))
