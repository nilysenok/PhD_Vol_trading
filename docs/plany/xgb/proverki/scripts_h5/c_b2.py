"""(в) Критерий В2 против базы T2S5.K2 (КЛ1) на dev: бумаги / годы / кризис 2020-02-01…2020-04-30 / ворота full. Свой код; сверка с STUPENI.csv и RESHENIE.csv лестницы.
Проверяются XL6·К1 (принимаемая), для различимости критерия — XL6·К0 и I5·К1. Пишет VH5_C_B2.csv, VH5_C_B2_TICKERS.csv, VH5_C_B2_YEARS.csv."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vh5lib as V  # noqa: E402

LIM, MIN_T, MIN_Y, BUF = 1.0, 14, 4, 0.97
STEP = V.ROOT / "docs/plany/lestnicy/XG5/rezultat/STUPENI.csv"
TSELI = V.ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv"


def target_h5() -> float:
    with open(TSELI, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Модель"] == "XGBoost" and r["h"] == "h=5":
                return float(r["Цель"].replace(",", "."))
    raise LookupError


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def b2(La_full, Lb_full, gate_cut):
    """La, Lb — таблицы потерь кандидата и базы на общих строках (full). Возвращает показатели В2 и разложения."""
    A, B = V.common_rows(V.WINDOWS["dev"](La_full), V.WINDOWS["dev"](Lb_full))
    ta, tb = A.groupby("ticker")["loss"].mean(), B.groupby("ticker")["loss"].mean()
    tick = pd.Series({t: pct(ta[t], tb[t]) for t in ta.index})
    ya = {y: g.groupby("ticker")["loss"].mean() for y, g in A.groupby("year")}
    yb = {y: g.groupby("ticker")["loss"].mean() for y, g in B.groupby("year")}
    assert all(len(v) == 17 for v in ya.values()) and set(ya) == {2017, 2018, 2019, 2020, 2021}
    year = pd.Series({y: pct(ya[y].mean(), yb[y].mean()) for y in ya})
    w = (A["date"] >= "2020-02-01") & (A["date"] <= "2020-04-30")
    cr = pct(A[w].groupby("ticker")["loss"].mean().mean(), B[w].groupby("ticker")["loss"].mean().mean())
    Fa, Fb = V.common_rows(V.WINDOWS["full"](La_full), V.WINDOWS["full"](Lb_full))
    m_full = V.m17(Fa)
    out = {"loss_dev_pct": pct(ta.mean(), tb.mean()), "tickers_ok": int((tick <= LIM).sum()), "years_ok": int((year <= LIM).sum()), "crisis_pct": cr, "m17_full": m_full,
           "n_dev_rows": len(A), "n_crisis_rows": int(w.sum()), "max_ticker_pct": float(tick.max()), "max_year_pct": float(year.max())}
    out["gate"] = round(BUF * gate_cut, 6)
    out["pass_gate"] = m_full <= out["gate"]
    out["pass_tickers"], out["pass_years"], out["pass_crisis"] = out["tickers_ok"] >= MIN_T, out["years_ok"] >= MIN_Y, bool(np.isfinite(cr) and cr <= LIM)
    out["B2"] = all(out[k] for k in ("pass_gate", "pass_tickers", "pass_years", "pass_crisis"))
    return out, tick, year


def main():
    P = V.panel()
    base = V.loss_table(V.version(V.k2_paths(), P))
    cand = {"XL6K1": V.loss_table(V.version(V.xl6_paths(), P)), "XL6K0": V.loss_table(V.version(V.xl6_paths(), P, cal=False)), "I5K1": V.loss_table(V.version(V.i5_paths(), P))}
    tgt = target_h5()
    steps = pd.read_csv(STEP, decimal=",")
    rows, tt, yy = [], [], []
    for name, L in cand.items():
        o, tick, year = b2(L, base, tgt)
        rows.append({"series": name, "target_full": tgt, **o})
        tt += [{"series": name, "ticker": t, "loss_pct": v, "ok": v <= LIM} for t, v in tick.items()]
        yy += [{"series": name, "year": int(y), "loss_pct": v, "ok": v <= LIM} for y, v in year.items()]
    R = pd.DataFrame(rows)
    # сверка с записью лестницы (STUPENI.csv: XL6.К1, XL6.К0, UPR8.XG5.I5 К1 — по id)
    rec = {"XL6K1": "LAD.XG5.XL6.К1", "XL6K0": "LAD.XG5.XL6.К0", "I5K1": "UPR8.XG5.I5"}
    cmp_rows = []
    for name, rid in rec.items():
        r = steps[steps["id"] == rid]
        if not len(r):
            continue
        r = r.iloc[0]
        o = R[R.series == name].iloc[0]
        cmp_rows.append({"series": name, "id": rid, "loss_mine": o.loss_dev_pct, "loss_rec": r["потеря_dev_к_K2_%"], "tick_mine": o.tickers_ok, "tick_rec": r["бумаг_потеря<=1,0_из_17"],
                         "years_mine": o.years_ok, "years_rec": r["лет_потеря<=1,0_из_5"], "crisis_mine": o.crisis_pct, "crisis_rec": r["кризис_2020-02..04_к_K2_%"], "full_mine": o.m17_full})
    C = pd.DataFrame(cmp_rows)
    V.save_csv(R, "VH5_C_B2.csv")
    V.save_csv(pd.DataFrame(tt), "VH5_C_B2_TICKERS.csv")
    V.save_csv(pd.DataFrame(yy), "VH5_C_B2_YEARS.csv")
    V.save_csv(C, "VH5_C_B2_SVERKA.csv")
    pd.set_option("display.width", 250)
    print(R.to_string())
    print(C.to_string())
    print(pd.DataFrame(tt).query("series=='XL6K1'").to_string())
    print(pd.DataFrame(yy).query("series=='XL6K1'").to_string())


if __name__ == "__main__":
    main()
