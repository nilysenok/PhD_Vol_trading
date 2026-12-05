"""G8: М17 пробы (ансамбль ½ F3 + ½ MON до слоёв) и тот же М17 при подогнанном масштабе (f·c, c = среднее y/f на строках года — потолок, диагностика: убирает смещение уровня, которое в действующей версии
выравнивают слои). Только dev."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import g4_diag as G4  # noqa: E402
import g5_probe as G5  # noqa: E402
import g6_table as G6  # noqa: E402


def main() -> None:
    pn = L.load_panel()
    pr, X, y, cols = L.own_matrix61(pn)
    pr["tp"] = pr["tp22"]
    rows = []
    for Y in L.YEARS:
        test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
        for p in ["P0", "P1x", "P2", "P3", "P4", "P5_refit", "P6", "P7", "P8", "P9", "P10", "P11", "ref63"]:
            lf = {}
            for m in G5.MEMBERS:
                if p == "ref63":
                    fs = sorted(L.H22S.glob(f"H22-63.{m}.y{Y}.s42.b00.*.npy"), key=lambda q: q.stat().st_mtime)
                    lf[m] = np.load(fs[-1])
                else:
                    lf[m], _ = G6.load(p, m, Y)
            if lf[m] is None:
                break
            if len(lf) < 2:
                continue
            d =G4.decomp(pr, test, (lf["F3"] + lf["MON"]) / 2)
            rows.append({"шаг": Y, "проба": p, "M17": d["M17"], "M17_подогнан_масштаб": d["M17_масштаб_подогнан"], "смещение_ln": d["смещение_ln(y/f)"]})
    t = pd.DataFrame(rows)
    t.to_csv(L.OUT / "G8_masshtab.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("М17 до слоёв"), print(t.pivot(index="проба", columns="шаг", values="M17").to_string())
        print("М17 при подогнанном масштабе (потолок)"), print(t.pivot(index="проба", columns="шаг", values="M17_подогнан_масштаб").to_string())


if __name__ == "__main__":
    main()
