"""Общая панель гибрида: ключ (ticker, date), прогнозы трёх компонент рядом (Z01).

`python3 -m models_v2.gl3v.gibrid.panel --build` пишет `data/regen/gl3v_gibrid/panel/PANEL_{full,T2019,Y2026}_h{1,5,22}.parquet`.
Объединение ключей внешнее: строки, которых нет у компоненты, остаются с NaN и флагом `in_<комп>` = False (расхождения не подавляются).
`v_m17` — строка входит в М17 гибрида: год даты прогноза в окне периода, rv > 0, прогнозы всех компонент периода есть и конечны.
Окно: full — 2017–2025, T2019 — 2019, Y2026 — 2026. У XGBoost рядов Y2026 нет — в панели Y2026 его столбцы пусты и в v_m17 не требуются.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import chtenie as C, metr, puti

KOMP = ("harj", "lgbm", "xgb")
OKNO = {"full": (2017, 2025), "T2019": (2019, 2019), "Y2026": (2026, 2026)}
OUT = puti.REPO / "data/regen/gl3v_gibrid/panel"


def fajl(period: str, h: int):
    return OUT / f"PANEL_{period}_h{h}.parquet"


def komponenta(comp: str, period: str, h: int):
    """Ряд компоненты в панельных именах (f_, loss_, tp_, rv_, in_) или None, если ряда нет."""
    ry, po = C.zagruzit(comp, period, h)
    if po is None:
        return None
    d = po[["ticker", "date", "tp", "rv", "f", "loss"]].rename(
        columns={c: f"{c}_{comp}" for c in ("tp", "rv", "f", "loss")})
    d[f"in_{comp}"] = True
    if comp == "xgb":
        d["f_xgb_opora"] = po["opora"].to_numpy()
    if comp == "lgbm" and h == 5:
        d = d.merge(C.zerna(period, h), on=["ticker", "date"], how="left")
    return d


def postroit(period: str, h: int) -> pd.DataFrame:
    """Панель периода и горизонта (внешнее объединение ключей трёх компонент)."""
    parts = [(c, komponenta(c, period, h)) for c in KOMP]
    have = [c for c, d in parts if d is not None]
    p = None
    for _, d in parts:
        if d is not None:
            p = d if p is None else p.merge(d, on=["ticker", "date"], how="outer")
    for c in KOMP:  # компонента без ряда (XGBoost в Y2026): пустые столбцы, схема одна
        if f"in_{c}" not in p:
            p[f"in_{c}"], p[f"tp_{c}"] = False, pd.Series(pd.NaT, index=p.index, dtype="datetime64[ns]")
            p[f"f_{c}"], p[f"loss_{c}"], p[f"rv_{c}"] = np.nan, np.nan, np.nan
        p[f"in_{c}"] = p[f"in_{c}"].eq(True)  # NaN после внешнего объединения — «нет строки»
    if "f_xgb_opora" not in p:
        p["f_xgb_opora"] = np.nan
    p["tp"] = p["tp_harj"].fillna(p["tp_lgbm"]).fillna(p["tp_xgb"])
    p["rv"] = p["rv_harj"].fillna(p["rv_lgbm"]).fillna(p["rv_xgb"])
    p["god"] = p["date"].dt.year
    ok = metr.okno(p, OKNO[period])
    for c in have:
        ok &= p[f"in_{c}"] & np.isfinite(p[f"f_{c}"]) & (p[f"f_{c}"] > 0)
    p["v_m17"] = ok
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def kolonki(h: int) -> list:
    base = ["ticker", "date", "tp", "rv", "god", "f_harj", "f_lgbm", "f_xgb", "f_xgb_opora"]
    z = [f"f_lgbm_z{s}" for s in (42, 43, 44)] if h == 5 else []
    return base + z + ["loss_harj", "loss_lgbm", "loss_xgb", "tp_harj", "tp_lgbm", "tp_xgb",
                       "rv_harj", "rv_lgbm", "rv_xgb", "in_harj", "in_lgbm", "in_xgb", "v_m17"]


def zapisat() -> list:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for period in OKNO:
        for h in puti.HORIZONTY:
            p = postroit(period, h)[kolonki(h)]
            p.to_parquet(fajl(period, h), index=False)
            out.append((period, h, len(p), int(p["v_m17"].sum()), puti.sha256(fajl(period, h))))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        for r in zapisat():
            print(*r)
    else:
        print(__doc__)
