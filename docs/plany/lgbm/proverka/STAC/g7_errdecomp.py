"""Разложение ln-ошибки e = ln F − ln RV члена-ансамбля (½ F3 + ½ MON, до слоёв) на строках года шага: смещение², рыночная компонента (среднее по бумагам на дату, отклонение от смещения), поперечная.
MSE_ln = смещение² + var(ē_дата) + mean(var внутри даты). Сравнивает пробы между собой и с сохранёнными рядами. Только dev."""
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


def parts(pr, test, lnf):
    d = pr.loc[test, ["date", "y"]].reset_index(drop=True)
    e = lnf - np.log(d["y"].to_numpy() + 1e-10)
    s = pd.Series(e)
    bias = float(s.mean())
    em = s.groupby(d["date"]).transform("mean")
    mkt = float(((em - bias) ** 2).mean())
    within = float(((s - em) ** 2).mean())
    return bias ** 2, mkt, within


def main() -> None:
    pn = L.load_panel()
    pr, X, y, cols = L.own_matrix61(pn)
    pr["tp"] = pr["tp22"]
    rows = []
    for Y in L.YEARS:
        test = np.flatnonzero((pr["date"].dt.year == Y).to_numpy())
        for st, nm in (("H22-61", "61 сохранённый"), ("H22-63", "63 сохранённый (23 собств.)")):
            lf = {}
            for mem in G5.MEMBERS:
                fs = sorted(L.H22S.glob(f"{st}.{mem}.y{Y}.s42.b00.*.npy"), key=lambda q: q.stat().st_mtime)
                lf[mem] = np.load(fs[-1])
            b, m, w = parts(pr, test, (lf["F3"] + lf["MON"]) / 2)
            rows.append({"шаг": Y, "проба": st, "вариант": nm, "смещение²": b, "рынок(дата)": m, "поперечная": w})
        for p in ("P0", "P1", "P1x", "P2", "P3", "P4", "P5_refit", "P6", "P7", "P8", "P9", "P10"):
            lf = {}
            for mem in G5.MEMBERS:
                raw, _ = G6.load(p, mem, Y)
                if raw is None:
                    break
                lf[mem] = raw
            if len(lf) < 2:
                continue
            b, m, w = parts(pr, test, (lf["F3"] + lf["MON"]) / 2)
            rows.append({"шаг": Y, "проба": p, "вариант": G6.NAMES.get(p, p), "смещение²": b, "рынок(дата)": m, "поперечная": w})
    t = pd.DataFrame(rows)
    t["MSE_ln"] = t["смещение²"] + t["рынок(дата)"] + t["поперечная"]
    t.to_csv(L.OUT / "G7_razlozhenie_oshibki.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format, "display.max_colwidth", 60):
        for Y in L.YEARS:
            print(f"--- шаг {Y}")
            print(t[t["шаг"] == Y].drop(columns="шаг").to_string(index=False))


if __name__ == "__main__":
    main()
