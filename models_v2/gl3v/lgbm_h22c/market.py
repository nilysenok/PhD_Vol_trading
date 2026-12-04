"""Рыночные ряды по дате d (только RV дней ≤ d) и режим «затухание всплеска» (H22-8). Файлов не читает."""
from __future__ import annotations

import numpy as np
import pandas as pd

MINX = 12  # № 96: рыночное среднее ln RV по дате — только если на дате ≥ 12 бумаг с RV > 0 (как MINB слоя «срез»); иначе x = NaN, слой на дате выключен
K, MEM = 2.0, 66  # порог всплеска (× долгого уровня) и память (дат) карточки H22-8
SHIFT_CTRL = 252  # контроль режима: сдвиг назад на 252 даты


def market(P: pd.DataFrame) -> pd.DataFrame:
    """P: date, ticker, rv. По дате d: x — среднее ln RV по бумагам; s5, s22 — средние x за 5, 22 дат; L504 — среднее x за 504 даты (не меньше 126);
    mx66, mx126 — максимум s5 за 66, 126 дат; dev — отклонение x от среднего x за 22 ПРЕДЫДУЩИЕ даты (для календарных коэффициентов). Всё — по дням ≤ d."""
    q = P[P["rv"] > 0]
    g = np.log(q["rv"]).groupby(q["date"])
    X = pd.DataFrame({"x": g.mean(), "n": g.size()}).sort_index()
    X.loc[X["n"] < MINX, "x"] = np.nan
    x = X["x"]
    X["s5"], X["s22"] = x.rolling(5).mean(), x.rolling(22).mean()
    X["L504"] = x.rolling(504, min_periods=126).mean()
    for w in (66, 126):
        X[f"mx{w}"] = X["s5"].rolling(w).max()
    X["dev"] = x - x.shift(1).rolling(22).mean()
    return X


def fade_mask(X: pd.DataFrame, k: float = K, mem: int = MEM, shift: int = 0) -> pd.Series:
    """Режим «затухание»: mx − L504 > ln k и s5 − L504 ≤ ln k (по дате). shift ≥ 0 сдвигает ряды назад на shift дат (контроль 252); shift < 0 — будущее, отказ.
    Где ряд не определён — режима нет (слой выключен, подстановок нет)."""
    if shift < 0:
        raise ValueError("shift < 0: режим по будущим датам")
    c = lambda col: X[col].shift(shift)  # noqa: E731
    lk = float(np.log(k))
    return ((c(f"mx{mem}") - c("L504")) > lk) & ((c("s5") - c("L504")) <= lk)
