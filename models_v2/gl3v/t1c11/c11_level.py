"""T1 цикл 11 (h = 22), ступень L1 (RQC): устойчивая калибровка уровня по закрытым парам — обрезка отношений y/F по прошлому и предел скорости пути множителя (карточка, разд. 2.1).

Кадр: date, ticker, rv (факт y), f (прогноз F), tp (t⁺ цели). Закрытая пара для прогноза дня d — t⁺ ≤ d. Сетка сессий — различные даты ряда и цели (как у `kal.pit` КЛ6/КЛ6b).
При q = 1 и ρ = ∞ путь равен КЛ6b (`kal.pit`) до округления exp(ln ·). `arrived`, `step_limit` — точки подмены для мутантов."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit

from . import c11_spec as S


def _dates(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).to_numpy("datetime64[ns]")


def arrived(r_sorted: np.ndarray, end: int) -> np.ndarray:
    """Отношения пар, закрытых к сессии (включительно): первые `end` в порядке прихода."""
    return r_sorted[:end]


def step_limit(target: float, cur: float, rho: float) -> float:
    """Новый ln a: шаг к цели не больше ρ за сессию."""
    return cur + float(np.clip(target - cur, -rho, rho))


def rqc(df: pd.DataFrame, hl: int = S.HL, q: float = S.Q_CLIP, rho: float = S.RHO, min_pairs: int = S.MIN_PAIRS) -> np.ndarray:
    """Множитель a по строкам `df` (в порядке строк). До `min_pairs` закрытых пар a = 1."""
    d, tp = _dates(df["date"]), _dates(df["tp"])
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    g = (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)
    grid = np.unique(np.concatenate([d, tp]))
    kt = np.searchsorted(grid, tp[g])
    o = np.argsort(kt, kind="stable")
    r, kt = (y[g] / f[g])[o], kt[o]
    edge = np.searchsorted(kt, np.arange(len(grid) + 1))
    lam, s, w, cnt, la, path = 0.5 ** (1.0 / hl), 0.0, 0.0, 0.0, 0.0, np.zeros(len(grid))
    for k in range(len(grid)):
        a_e, a_n = 0.0, edge[k + 1] - edge[k]
        if a_n:
            chunk = r[edge[k]:edge[k + 1]]
            for v in np.minimum(chunk, np.quantile(arrived(r, edge[k + 1]), q)):
                a_e += v
        s, w, cnt = lam * s + a_e, lam * w + a_n, cnt + a_n
        la = step_limit(np.log(s / w) if cnt >= min_pairs else 0.0, la, rho)
        path[k] = la
    return np.exp(path[np.searchsorted(grid, d)])


def apply(base: pd.DataFrame, **kw) -> pd.DataFrame:
    """Ряд L1: B0 × a."""
    a = rqc(base, **kw)
    return base.assign(f=base["f"].to_numpy(float) * a, c=a)


def ref_kl6b(base: pd.DataFrame) -> pd.DataFrame:
    """REF.KL6b: B0 × КЛ6b (`kal.pit`, толкование (31))."""
    c = pit.factor(base, "KL6b")
    return base.assign(f=base["f"].to_numpy(float) * c, c=c)
