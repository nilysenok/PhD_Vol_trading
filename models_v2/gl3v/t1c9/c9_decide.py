"""T1 цикл 9 (h = 22): правило принятия на dev (карточка `T1/C9/C9_CARD.md`, разд. 3).

Вариант принят, если выполнены все условия: (1) правило (24) против B0 (`kal.evalu.accepted`: снижение М17 ≥ 0,5 %, лучше в ≥ 3 годах из 5, DM p < 0,10);
(2) М17 ниже, чем у CL; (3) М17 ниже, чем у CM своего варианта; (4) p по перестановкам CU < 0,10; (5) для I2 — М17 ниже, чем у I1. Из принятых выбирается
простейший (I1 < I2), если он не больше чем на TIE % хуже лучшего принятого."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import evalu

from . import c9_spec as S

P_PERM_MAX = 0.10
TIE = evalu.TIE


def p_perm(x: np.ndarray, m17: float) -> tuple:
    """(k, p): k — число реализаций контроля с М17 не выше, чем у варианта; p = (1 + k)/(m + 1)."""
    k = int((np.asarray(x) <= m17).sum())
    return k, (1 + k) / (len(x) + 1)


def decide_rows(rows: list, dr: pd.DataFrame) -> list:
    """`rows` — строки `evalu.check` с ключом `variant` (I1, I2, CL, CM-I1, CM-I2); `dr` — реализации CU (variant, M17). Дописывает показатели и решение."""
    by = {r["variant"]: r for r in rows}
    for v in S.VARIANTS:
        r = by[v]
        x = dr[dr["variant"] == v]["M17"].to_numpy()
        k, p = p_perm(x, r["M17"])
        r |= {"M17_CL": by["CL"]["M17"], "M17_CM": by[f"CM-{v}"]["M17"], "ctrl_min": x.min(), "ctrl_median": float(np.median(x)), "ctrl_max": x.max(), "k_le": k, "p_perm": p}
        r |= {"ok24": evalu.accepted(r), "beats_CL": bool(r["M17"] < r["M17_CL"]), "beats_CM": bool(r["M17"] < r["M17_CM"]), "perm_ok": bool(p < P_PERM_MAX)}
        r["abl_ok"] = bool(r["M17"] < by["I1"]["M17"]) if v == "I2" else True
        r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["beats_CM"] and r["perm_ok"] and r["abl_ok"])
    ok = {v: by[v] for v in S.VARIANTS if by[v]["accepted"]}
    best = min((r["M17"] for r in ok.values()), default=None)
    pick = next((v for v in S.VARIANTS if v in ok and ok[v]["M17"] <= best * (1 + TIE / 100)), None)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows
