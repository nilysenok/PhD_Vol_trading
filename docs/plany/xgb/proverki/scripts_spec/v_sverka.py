"""Сверка МОЕЙ реализации (vlib) с функциями проекта вне xgbfix на одном ряде: h5, текущая XL6·К1 (3 зерна) против точной HAR-J.

Кадры собираются моим кодом (обрезка ≤ 2025 при чтении, КЛ1 — моя `kl1`); проект применяется к ТЕМ ЖЕ кадрам:
`kal.pit.factor` (КЛ1), `common.evalq.align/d1`, `common.m17`, `stat.core.dm_m17`. Модули xgbfix не импортируются.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[4]))
import vlib as V  # noqa: E402
import v_core as C  # noqa: E402
from models_v2.gl3v.common import evalq, m17 as pm17  # noqa: E402
from models_v2.gl3v.kal import pit  # noqa: E402
from models_v2.gl3v.stat import core as pcore  # noqa: E402

OUT = HERE.parent
res: list = []


def rec(name, mine, proj, tol=1e-12):
    ok = abs(mine - proj) <= tol
    res.append(dict(check=name, mine=mine, project=proj, absdiff=abs(mine - proj), ok=ok))
    print(("OK   " if ok else "FAIL ") + f"{name}: моё {mine:.12f} проект {proj:.12f} |Δ| {abs(mine - proj):.2e}")


def main() -> int:
    h = 5
    o = V.frame(V.PRINT / f"xgboost_h{h}_annual.parquet", "rv_pred", "rv_actual")
    tp = V.tp_panel(h, sorted(o["ticker"].unique()))
    raw = [pd.concat([V.frame(V.RG / f"LEST/XG5/LEST.XG5.XL6_{w}_s{s}.parquet", "F", "y") for w in ("dev", "add")], ignore_index=True) for s in C.SEEDS]
    mine_cal = [V.kl1(r, tp) for r in raw]
    # 1. КЛ1: моя против pit.factor проекта (те же кадры и тот же t⁺)
    mx = 0.0
    proj_cal = []
    for r, mc in zip(raw, mine_cal):
        fr = r.merge(tp[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")
        k = pit.factor(fr, "KL1")
        mx = max(mx, float(np.abs(fr["f"].to_numpy() * k / mc["f"].to_numpy() - 1).max()))
        proj_cal.append(r.assign(f=r["f"].to_numpy() * k))
    rec("КЛ1: max отн. расхождение множителя (3 зерна)", mx, 0.0, 1e-13)
    har = V.frame(V.RG / C.HAR_EXACT[h][0], C.HAR_EXACT[h][1], "rv")
    # 2. align + М17 + D1 проекта на кадрах (зёрна усредняются потерями: align по каждому кадру, среднее столбцов)
    L = evalq.align({"s0": mine_cal[0], "s1": mine_cal[1], "s2": mine_cal[2], "har": har})
    L["x"] = L[["s0", "s1", "s2"]].mean(axis=1)
    pm = float(pm17.m17(pm17.per_ticker(L, ["x"], range(2017, 2026)))["x"])
    pd1 = float(evalq.d1(L, ["x"])["x"])
    mine_itog = pd.read_csv(OUT / "V_ITOG.csv").set_index(["h", "ser"])
    rec("М17 full XL6·К1", float(mine_itog.loc[(5, "cur"), "M17"]), pm)
    rec("D1 full XL6·К1", float(mine_itog.loc[(5, "cur"), "D1"]), pd1)
    # 3. DM проекта
    r = pcore.dm_m17([mine_cal[i] for i in range(3)], [har], h, "full")
    md = pd.read_csv(OUT / "V_DM.csv")
    m = md[(md.h == 5) & (md.ser == "cur") & (md.base == "exact") & (md.window == "full")].iloc[0]
    rec("DM (HLN) XL6·К1 против точной HAR-J", float(m.dm), float(r["dm_hln"]), 1e-9)
    rec("p односторонний", float(m.p1), float(r["p1"]), 1e-9)
    rec("разница %, моя = 100(a/b − 1) из m17_a, m17_b проекта", float(m.rel), float(100 * (r["m17_a"] / r["m17_b"] - 1)), 1e-9)
    rec("лаг NW", float(m.lag), float(r["lag"]), 0)
    rec("T", float(m["T"]), float(r["T"]), 0)
    # 4. то же для печатной против точной HAR-J h5
    r2 = pcore.dm_m17([o], [har], h, "full")
    m2 = md[(md.h == 5) & (md.ser == "orig") & (md.base == "exact") & (md.window == "full")].iloc[0]
    rec("DM (HLN) печатная h5 против точной", float(m2.dm), float(r2["dm_hln"]), 1e-9)
    rec("p односторонний печатная h5", float(m2.p1), float(r2["p1"]), 1e-9)
    pd.DataFrame(res).to_csv(OUT / "V_SVERKA_PROEKT.csv", index=False)
    return 0 if all(x["ok"] for x in res) else 1


if __name__ == "__main__":
    sys.exit(main())
