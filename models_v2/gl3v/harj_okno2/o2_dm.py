"""HARJ-OKNO2: тест Дибольда — Мариано каждого окна против O2.W62 (карточка, п. 2). Ядро и два варианта («карточка», «проект») — функции `harj_okno.ok_dm` (знак: d = потеря базового − потеря окна, d > 0 — окно лучше;
p двусторонний; ACF(1) ряда d); сюда добавлен p с поправкой Холма на шесть сравнений (окон) внутри (горизонт, период, вариант). Старый пакет не правится: список окон и базовое подставляет `o2_metriki.based`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_okno import ok_dm as DM

from . import o2_metriki as MT, o2_spec as S

GROUP = ["h", "period", "variant"]


def holm(p) -> np.ndarray:
    """p с поправкой Холма (Holm, 1979): p_(i) → max_{j ≤ i} min(1, (m − j + 1)·p_(j)) по возрастанию p; m = число сравнений; порядок результата — как у входа; NaN — ошибка (тихого пропуска нет)."""
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Холм: p не конечен (вырожденный тест); сравнение исключить явно")
    m, order = len(p), np.argsort(p, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.maximum.accumulate(adj)
    return out


def dm_table(R: dict) -> pd.DataFrame:
    """OKNO2_DM: каждое окно кроме базового × h × период (А, Б) × вариант; `p2_holm` — по шести окнам внутри (h, период, вариант); значимость по `p2_holm` — `znachimo_holm`."""
    with MT.based():
        t = DM.dm_table(R)
    t["p2_holm"] = np.nan
    for _, idx in t.groupby(GROUP).groups.items():
        if len(idx) != len(S.IDS) - 1:
            raise ValueError(f"Холм: в группе {len(idx)} сравнений, ожидалось {len(S.IDS) - 1}")
        t.loc[idx, "p2_holm"] = holm(t.loc[idx, "p2"].to_numpy())
    t["znachimo_holm"] = ["нет" if not p < DM.ALPHA else ("лучше" if d > 0 else "хуже") for p, d in zip(t["p2_holm"], t["mean_d"])]
    return t
