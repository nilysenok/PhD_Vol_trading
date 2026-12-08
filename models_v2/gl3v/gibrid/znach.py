"""Значимость по У-08 (Z03, карточка К01): тест Дибольда — Мариано на ряде d_t записки XGBoost, база — HAR-J K14.

Ряд d_t — `metr.d_t` (сумма = разность М17, плюс — правило лучше базы). Дисперсия — Ньюи — Уэст, ядро Бартлетта, лаг L = max(h − 1, ⌊4·(T/100)^(2/9)⌋).
Основной p — двусторонний по нормальному закону; рядом: односторонний («правило лучше»), поправка Харви — Лейбурна — Ньюболда (t с T − 1 степенью), Холм.
Готовые `stat.core.nw_lrv` и `hln_factor` используются; лаг и p — карточки (в `core.lag_of` лаг другой: h − 1 + ⌈…⌉).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import metr
from ..stat import core


def lag_nw(T: int, h: int) -> int:
    """L = max(h − 1, ⌊4·(T/100)^(2/9)⌋) — карточка К01."""
    return max(h - 1, int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0))))


def dm(d, h: int) -> dict:
    """DM по ряду d: статистика, p двусторонний и односторонний (нормальный), то же с поправкой HLN (t, T − 1). Нулевая дисперсия — NaN и p = 1."""
    d = np.asarray(d, dtype=float)
    T = len(d)
    L = lag_nw(T, h)
    mean = float(d.mean())
    with np.errstate(all="ignore"):  # на macOS matmul даёт ложные предупреждения FPE (в core.nw_lrv)
        lrv = core.nw_lrv(d, L)
    out = {"T": T, "lag": L, "mean_d": mean, "lrv": lrv}
    if not lrv > 0.0:
        return out | {k: (float("nan") if k.startswith("dm") else 1.0) for k in ("dm", "p2", "p1", "dm_hln", "p2_hln", "p1_hln")}
    z = mean / math.sqrt(lrv / T)
    zh = z * core.hln_factor(T, h)
    return out | {"dm": z, "p2": float(2 * sps.norm.sf(abs(z))), "p1": float(sps.norm.sf(z)),
                  "dm_hln": zh, "p2_hln": float(2 * sps.t.sf(abs(zh), T - 1)), "p1_hln": float(sps.t.sf(zh, T - 1))}


def holm(p) -> np.ndarray:
    """Поправка Холма: p_(i)·(m − i + 1) по возрастанию, монотонно неубывающая, не выше 1; порядок входа сохраняется."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate(p[o] * (m - np.arange(m))))
    out = np.empty(m)
    out[o] = adj
    return out


def protiv_harj(panel: pd.DataFrame, col: str, h: int, god=(2017, 2025), bez_2022: bool = False) -> dict:
    """DM правила `col` против HAR-J (`f_harj`) на строках окна; `bez_2022` — строки 2022 года по дате прогноза отброшены."""
    P = panel[panel["date"].dt.year != 2022] if bez_2022 else panel
    d = metr.d_t(P, col, "f_harj", god)
    return dm(d.to_numpy(), h) | {"m17_pravilo": metr.m17(P, col, god), "m17_harj": metr.m17(P, "f_harj", god)}


def s_holm(rows: list, kolonki=("p2", "p1", "p2_hln", "p1_hln")) -> list:
    """Холм на 3 (три горизонта full) и на 9 (три горизонта × full, T2019, full без 2022) по каждому правилу отдельно; rows — словари (pravilo, period, h, p…)."""
    df = pd.DataFrame(rows)
    for k in kolonki:
        df[f"{k}_holm9"], df[f"{k}_holm3"] = np.nan, np.nan
        for _, g in df.groupby("pravilo"):
            df.loc[g.index, f"{k}_holm9"] = holm(g[k].to_numpy())
            f = g[g["period"] == "full"]
            df.loc[f.index, f"{k}_holm3"] = holm(f[k].to_numpy())
    return df.to_dict("records")
