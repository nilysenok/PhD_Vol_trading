"""T1 цикл 9 (h = 22): варианты I1, I2 и контроли CL, CM, CU (карточка `T1/C9/C9_CARD.md`, разд. 1–2).

Кадр ряда: столбцы date, ticker, rv (факт y), f (прогноз F), tp (t⁺ цели), строки каждой бумаги — по датам. I2 — геометрическая смесь с весом ½ (объявлен);
δ = ln F_вариант − ln F_B0. CM: ln F_B0 + δ̄ (среднее δ своей бумаги по DELTA_W датам, кончающимся днём d; меньше DELTA_MIN дат — 0).
CU: δ циклически сдвинут внутри бумаги на lag дат, B0 не тронут. CL: B0 × общая c по закрытым парам (КЛ3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit

from . import c9_spec as S


def _ln(f) -> np.ndarray:
    return np.log(np.asarray(f, dtype=float))


def mix(base: pd.DataFrame, i1: pd.DataFrame, w: float = S.WEIGHT) -> pd.DataFrame:
    """I2: ln F = w·ln F_B0 + (1 − w)·ln F_I1 на общих строках (порядок строк и ключи I1 и B0 обязаны совпасть)."""
    assert (base[["date", "ticker"]].to_numpy() == i1[["date", "ticker"]].to_numpy()).all(), "ряды B0 и I1 на разных строках"
    return i1.assign(f=np.exp(w * _ln(base["f"]) + (1.0 - w) * _ln(i1["f"])))


def delta(base: pd.DataFrame, var: pd.DataFrame) -> np.ndarray:
    """δ = ln F_вариант − ln F_B0 по строкам."""
    return _ln(var["f"]) - _ln(base["f"])


def delta_bar(base: pd.DataFrame, d: np.ndarray, w: int = S.DELTA_W, mn: int = S.DELTA_MIN) -> np.ndarray:
    """PIT-среднее δ своей бумаги по w датам, кончающимся днём d (строка d включена); при < mn датах — 0."""
    s = pd.Series(d, index=base.index).groupby(base["ticker"].to_numpy(), sort=False)
    return s.transform(lambda x: x.rolling(w, min_periods=mn).mean()).fillna(0.0).to_numpy(float)


def cm(base: pd.DataFrame, var: pd.DataFrame) -> pd.DataFrame:
    """CM: механизм разрушен, средний сдвиг уровня сохранён."""
    return var.assign(f=np.exp(_ln(base["f"]) + delta_bar(base, delta(base, var))))


def shift(base: pd.DataFrame, d: np.ndarray, lag: int) -> np.ndarray:
    """δ, циклически сдвинутый внутри бумаги на lag дат (строки каждой бумаги — по возрастанию даты)."""
    out = np.empty(len(d))
    for ix in base.groupby("ticker", sort=False).indices.values():
        out[ix] = np.roll(d[ix], int(lag))
    return out


def cu(base: pd.DataFrame, var: pd.DataFrame, lag: int) -> pd.DataFrame:
    """CU: привязка ко времени разрушена; B0 в F берётся как есть."""
    return var.assign(f=np.exp(_ln(base["f"]) + shift(base, delta(base, var), lag)))


def cl(base: pd.DataFrame) -> pd.DataFrame:
    """CL: только уровень — B0 × c (среднее y/F по закрытым парам, КЛ3)."""
    c = pit.factor(base, "KL3")
    return base.assign(f=base["f"].to_numpy(float) * c, c=c)


def lags(n_dates: int, k: int = S.N_DRAWS, seed: int = S.SEED) -> np.ndarray:
    """k различных лагов из [LAG_MARGIN; n − LAG_MARGIN] (seed объявлен в карточке)."""
    return np.random.default_rng(seed).choice(np.arange(S.LAG_MARGIN, n_dates - S.LAG_MARGIN + 1), size=k, replace=False)
