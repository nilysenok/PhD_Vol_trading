"""G9: ансамбль проб под слоями (срез → пол → потолок → календарь, `lgbm_h22bag.score.ensemble`, тот же код, что у ENS.K): в сохранённые ряды зерна 42 (F3 и MON действующих членов) подставляется шаг пробы
(по одному шагу за раз, 2019 или 2021), оценивается М17 года подставленного шага. Остальные шаги — действующие, зерно 42 (одно зерно, не три: числа не равны ENS.K 0,434 и не равны BAG; сравнивать только между собой).
Только dev."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import g5_probe as G5  # noqa: E402
import g6_table as G6  # noqa: E402

from models_v2.gl3v.lgbm_h22bag import score as SC  # noqa: E402
from models_v2.gl3v.lgbm_h22n import panel as PP  # noqa: E402
from models_v2.gl3v.lgbm_irao import probe as P  # noqa: E402


def main() -> None:
    t0 = time.time()
    w = SC.build_world(L.R)
    D, e = w["D"], w["e"]
    print(f"мир построен за {time.time() - t0:.0f} с; строк dev-кадра {len(D)}, столбцы n42 / m42: {'n42' in D.columns} / {'m42' in D.columns}")
    pr0, X0, y0, c0 = PP.build_matrix(L.R)
    keys = SC.Keys(pr0, D)
    sizes = {Y: len(keys.test[Y]) for Y in keys.years}
    offs, o = {}, 0
    for Y in keys.years:
        offs[Y], o = o, o + sizes[Y]
    f3_0, mon_0 = D["n42"].to_numpy(float), D["m42"].to_numpy(float)
    yr = D["date"].dt.year.to_numpy()
    base = SC.ensemble(e, f3_0, mon_0)
    rows = []
    variants = ["P0", "P1x", "P2", "P3", "P4", "P5_refit", "P6", "P7", "P8", "P9", "P10", "P11", "P4_w", "P10_w", "P10n", "ref63"]
    for Y in L.YEARS:
        m = yr == Y
        rows.append({"шаг": Y, "проба": "действующие s42 (база)", "M17_под_слоями": SC.year_m17(D, base, Y)})
        for p in variants:
            lf = {}
            for mem in G5.MEMBERS:
                if p == "ref63":
                    fs = sorted(L.H22S.glob(f"H22-63.{mem}.y{Y}.s42.b00.*.npy"), key=lambda q: q.stat().st_mtime)
                    lf[mem] = np.load(fs[-1])
                else:
                    lf[mem], _ = G6.load(p, mem, Y)
                if lf[mem] is None:
                    break
            if len(lf) < 2 or lf["MON" if "MON" in lf else "F3"] is None:
                continue
            f3, mon = f3_0.copy(), mon_0.copy()
            idx = keys.pos[m] - offs[Y]
            f3[m], mon[m] = P.f_of(lf["F3"])[idx], P.f_of(lf["MON"])[idx]
            ff = SC.ensemble(e, f3, mon)
            rows.append({"шаг": Y, "проба": p, "M17_под_слоями": SC.year_m17(D, ff, Y)})
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G9_pod_sloyami.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(t.pivot(index="проба", columns="шаг", values="M17_под_слоями").to_string())
    print(f"всего {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
