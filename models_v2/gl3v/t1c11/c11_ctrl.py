"""T1 цикл 11 (h = 22): контроли CL, REF.KL6b, CM, CU и правило принятия кандидатов P3, Q1, D1, L1 на dev (карточка, разд. 3). Построение контролей — общий код цикла 9 (`t1c9.c9_vars`).

Принят, если: (1) (24) против B0; (2) М17 ниже, чем у CL; (3) ниже, чем у CM своего варианта; (4) p по перестановкам CU < 0,10; (5) абляция: ниже рядов `S.ABL[v]`.
Из принятых — простейший (порядок S.SELECT), если не более чем на TIE % хуже лучшего принятого."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t1c8.c8_tables import m17_dev
from models_v2.gl3v.t1c9 import c9_vars as V

from . import c11_level as LV, c11_spec as S

P_PERM_MAX, TIE = 0.10, evalu.TIE


def controls(base: pd.DataFrame, vs: dict) -> dict:
    """{CL, REF.KL6b, CM-v}: CL — B0 × c (КЛ3); REF.KL6b — B0 × КЛ6b; CM-v — ln F_B0 + δ̄ кандидата v."""
    return {"CL": V.cl(base), "REF.KL6b": LV.ref_kl6b(base)} | {f"CM-{v}": V.cm(base, var) for v, var in vs.items()}


def draws(n_dates: int, base: pd.DataFrame, vs: dict) -> pd.DataFrame:
    """Контроль CU: М17 dev при разрушенной привязке ко времени, S.N_DRAWS лагов из [LAG_MARGIN; n − LAG_MARGIN] (одни и те же у всех кандидатов)."""
    lg, rows = V.lags(n_dates, S.N_DRAWS, S.SEED), []
    for v, var in vs.items():
        for j, lag in enumerate(lg):
            rows.append({"variant": v, "draw": j, "lag": int(lag), "M17": m17_dev(base, V.cu(base, var, int(lag)))})
    return pd.DataFrame(rows)


def p_perm(x: np.ndarray, m17: float) -> tuple:
    """(k, p): k — число реализаций контроля с М17 не выше, чем у кандидата; p = (1 + k)/(m + 1)."""
    k = int((np.asarray(x) <= m17).sum())
    return k, (1 + k) / (len(x) + 1)


def decide_rows(rows: list, dr: pd.DataFrame, order: tuple = S.SELECT) -> list:
    """`rows` — строки `evalu.check` с ключом `variant` (кандидаты, диагностики, J1b, CL, REF.KL6b, CM-v); `dr` — реализации CU. Дописывает показатели условий и выбор."""
    by = {r["variant"]: r for r in rows}
    for v in order:
        r = by[v]
        x = dr[dr["variant"] == v]["M17"].to_numpy()
        k, p = p_perm(x, r["M17"])
        r |= {"M17_CL": by["CL"]["M17"], "M17_CM": by[f"CM-{v}"]["M17"], "ctrl_min": x.min(), "ctrl_median": float(np.median(x)), "ctrl_max": x.max(), "k_le": k, "p_perm": p}
        r |= {"ok24": evalu.accepted(r), "beats_CL": bool(r["M17"] < r["M17_CL"]), "beats_CM": bool(r["M17"] < r["M17_CM"]), "perm_ok": bool(p < P_PERM_MAX),
              "abl_ok": bool(all(r["M17"] < by[u]["M17"] for u in S.ABL[v])), "abl_vs": "+".join(S.ABL[v])}
        r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["beats_CM"] and r["perm_ok"] and r["abl_ok"])
    ok = {v: by[v] for v in order if by[v]["accepted"]}
    best = min((r["M17"] for r in ok.values()), default=None)
    pick = next((v for v in order if v in ok and ok[v]["M17"] <= best * (1 + TIE / 100)), None)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows
