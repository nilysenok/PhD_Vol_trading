"""Часть E диагностики В19-SV22 (добавлена после просмотра C1, раскрыто в PLAN_SV22.md): мир BAG (среднее 16 возмущённых реализаций)
под слоями ENS.K — ансамбль F3 × MON ½ (известный ответ 0,459742), только MON, только F3; и одиночные реализации «только MON».

Слои — конвейер ENS.K (`lgbm_h22m.pipeline.build`, кандидат H22-11.ENS.K без K1: дивидендные данные не читаются); импорт без правки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import sv22_lib as L

YEARS = (2017, 2018, 2019, 2020, 2021)


def env():
    from models_v2.gl3v.lgbm_h22m import pipeline, window as WM
    log: list = []
    o = pipeline.build(L.R, WM.DEV, WM.CANDS["H22-11.ENS.K"], "pit", log)
    if o["k"] is not None:
        raise SystemExit("отказ: конвейер ENS.K собрал входы K1")
    e = o["e"]
    if e.D["date"].max() > L.CUT_D or pd.to_datetime(e.D["tp"]).max() > L.CUT_T:
        raise SystemExit("отказ: кадр слоёв выходит за dev")
    L.READ.append("слои: lgbm_h22m.pipeline.build(R, DEV, H22-11.ENS.K, pit) — входы конвейера (панель dev, календарь kalendar_pit, MON_ALL, T3c3)")
    return e, o


def layered(e, pre: np.ndarray) -> np.ndarray:
    return e.layers4(e.s3(pre), True)


def part_e(D: pd.DataFrame, lnF: dict, lnF_b: dict) -> dict:
    """lnF — {член: ln F, среднее 16 × 3 (порядок кадра D)}; lnF_b — {член: массив 16 × строк (среднее 3 зёрен)}."""
    from models_v2.gl3v.lgbm_h22c.env import gmix
    e, o = env()
    ED = e.D
    pos = pd.MultiIndex.from_frame(D[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(ED[["date", "ticker"]]))
    if (pos < 0).any() or not np.allclose(D["rv"].to_numpy()[pos], ED["rv"].to_numpy(), rtol=1e-12):
        raise SystemExit("отказ: кадр слоёв не совпал с кадром ENS.K")
    E = ED[["date", "ticker", "rv"]].copy()
    ens_k = o["S"]["ENS"]
    known = L.m17(E, ens_k)
    if abs(known - 0.434424) > 5e-7:
        raise SystemExit(f"отказ: ENS.K по конвейеру {known}")
    f3b, monb = np.exp(lnF["F3"][pos]), np.exp(lnF["MON"][pos])
    rows = {"ENS.K (известный ответ)": ens_k,
            "BAG: F3 × MON ½ под слоями (известный ответ 0,459742)": layered(e, gmix(f3b, monb, 0.5)),
            "BAG: только MON под слоями": layered(e, monb),
            "BAG: только F3 под слоями": layered(e, f3b),
            "полный набор: только MON под слоями": layered(e, ED["mon"].to_numpy()),
            "BAG: MON до слоёв (справочно)": monb}
    base_bag = L.m17(E, rows["BAG: F3 × MON ½ под слоями (известный ответ 0,459742)"])
    if abs(base_bag - 0.459742) > 5e-7:
        raise SystemExit(f"отказ: BAG под слоями {base_bag}")
    yr = E["date"].dt.year.to_numpy()
    out = []
    for nm, f in rows.items():
        out.append({"ряд": nm, "M17_dev": L.m17(E, f), "к_BAG_%": L.eff(base_bag, L.m17(E, f)), "к_ENS.K_%": L.eff(known, L.m17(E, f)),
                    "без_2020_к_BAG_%": L.eff(L.m17(E, rows["BAG: F3 × MON ½ под слоями (известный ответ 0,459742)"], yr != 2020), L.m17(E, f, yr != 2020)),
                    **{f"M17_{Y}": L.m17(E, f, yr == Y) for Y in YEARS}})
    E1 = pd.DataFrame(out)
    sing = []
    for b in range(16):
        fm = layered(e, np.exp(lnF_b["MON"][b][pos]))
        fe = layered(e, gmix(np.exp(lnF_b["F3"][b][pos]), np.exp(lnF_b["MON"][b][pos]), 0.5))
        sing.append({"b": b + 1, "M17_только_MON": L.m17(E, fm), "M17_ансамбль": L.m17(E, fe), "M17_2020_только_MON": L.m17(E, fm, yr == 2020),
                     "M17_2020_ансамбль": L.m17(E, fe, yr == 2020)})
    E2 = pd.DataFrame(sing)
    return {"E1": E1, "E2": E2}
