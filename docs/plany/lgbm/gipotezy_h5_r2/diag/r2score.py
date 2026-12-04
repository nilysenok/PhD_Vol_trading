"""В12-H5R2: метрики правила приёма (i)–(vii) (PORYADOK.md, до счёта) и риск для full. Знак: плюс — кандидат лучше базы (QLIKE ниже)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import r2lib as R
from r2lib import K
from models_v2.gl3v.common import stats

YEARS = (2017, 2018, 2019, 2020, 2021)
H = 5
MIN_EFF, MIN_YEARS, WORST, MIN_TICK, P_DM, HALF = 0.5, 3, -2.0, 10, 0.10, 0.5
LAST19 = pd.Timestamp("2019-12-30")


def eff(a: float, b: float) -> float:
    return 100.0 * (1.0 - a / b)


def year_m17(L: pd.DataFrame) -> pd.Series:
    return L.assign(y=L["date"].dt.year).groupby(["y", "ticker"])["L"].mean().groupby(level=0).mean()


def m16(L: pd.DataFrame, drop: str = "MTLR") -> float:
    g = L[L["ticker"] != drop].groupby("ticker")["L"].mean()
    assert len(g) == 16
    return float(g.mean())


def dm_p(Lb: pd.DataFrame, Lc: pd.DataFrame) -> float:
    if np.array_equal(Lb["L"].to_numpy(), Lc["L"].to_numpy()):
        return float("nan")
    L = pd.DataFrame({"date": Lb["date"], "ticker": Lb["ticker"], "b": Lb["L"].to_numpy(), "c": Lc["L"].to_numpy()})
    return float(stats.dm(L, "b", "c", H)["nw"]["p1"])


def _lr(cand: list, m=slice(None)) -> tuple:
    ch = np.concatenate([(c["G"].to_numpy() != c["F"].to_numpy())[m] for c in cand])
    lr = np.concatenate([np.log(c["G"].to_numpy() / c["F"].to_numpy())[m] for c in cand])
    return ch, lr


def metrics(base: list, cand: list) -> dict:
    """base — кадры зёрен со столбцом F, cand — те же кадры со столбцом G."""
    Lb, Lc = K.losses(base, "F"), K.losses(cand, "G")
    mb, mc = K.m17(Lb), K.m17(Lc)
    yb, yc = year_m17(Lb), year_m17(Lc)
    ey = {int(y): eff(yc[y], yb[y]) for y in YEARS}
    tb, tc = Lb.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
    tail = R.tail_mask(Lb)
    assert int(tail.sum()) == 85, f"хвост 2019: {int(tail.sum())} строк"
    nt_b, nt_c = K.m17(Lb[~tail]), K.m17(Lc[~tail])
    seeds = [eff(K.m17(K.losses([c], "G")), K.m17(K.losses([b], "F"))) for b, c in zip(base, cand)]
    ch, lr = _lr(cand)
    out = {"М17 база": mb, "М17 dev": mc, "эффект dev, %": eff(mc, mb)}
    out |= {f"год {y}, %": ey[y] for y in YEARS}
    out |= {"лет лучше из 5": int(sum(v > 0 for v in ey.values())), "худший год, %": float(min(ey.values())),
            "бумаг лучше из 17": int((tc < tb).sum()), "p DM": dm_p(Lb, Lc)}
    out |= {f"зерно {s}, %": v for s, v in zip(K.SEEDS, seeds)}
    out |= {"эффект без хвоста 2019, %": eff(nt_c, nt_b), "эффект без MTLR, %": eff(m16(Lc), m16(Lb)),
            "эффект только MTLR, %": eff(float(tc["MTLR"]), float(tb["MTLR"])),
            "вклад хвоста 2019 в эффект, п. М17": K.contrib(Lb, tail) - K.contrib(Lc, tail),
            "доля строк меняет": float(ch.mean()), "строк меняет (среднее по зёрнам)": float(ch.sum() / len(cand)),
            "ср. множитель G/F (изменённые)": float(np.exp(lr[ch].mean())) if ch.any() else 1.0,
            "ср. множитель G/F (все)": float(np.exp(lr.mean())), "ср. |ln G/F| (все)": float(np.abs(lr).mean()),
            "доля изменённых вверх": float((lr[ch] > 0).mean()) if ch.any() else float("nan")}
    return out


def conditions(m: dict, ctrl: list) -> dict:
    e = m["эффект dev, %"]
    return {"(i)": e >= MIN_EFF, "(ii)": m["лет лучше из 5"] >= MIN_YEARS and m["худший год, %"] >= WORST, "(iii)": m["бумаг лучше из 17"] >= MIN_TICK,
            "(iv)": bool(m["p DM"] < P_DM), "(v)": all(m[f"зерно {s}, %"] > 0 for s in K.SEEDS),
            "(vi)": m["эффект без хвоста 2019, %"] >= 0 and m["эффект без MTLR, %"] >= 0,
            "(vii)": e > 0 and all(c < HALF * e for c in ctrl)}


def verdict(cond: dict) -> str:
    bad = [k for k, v in cond.items() if not v]
    return "принята" if not bad else "отказ " + " ".join(bad)


def test_m17(fz_cand: list, col: str = "G") -> dict:
    """Тест 2019 замороженного протокола: строки part == test, М17, вклады головы, хвоста MTLR и хвоста прочих (t⁺ > 2019-12-30) в М17."""
    T = [f[f["part"] == "test"].reset_index(drop=True) for f in fz_cand]
    L = K.losses(T, col)
    tail, mt = (L["tp"] > LAST19).to_numpy(), (L["ticker"] == "MTLR").to_numpy()
    return {"тест 2019 заморожен": K.m17(L), "тест: вклад хвоста": K.contrib(L, tail), "тест: вклад головы": K.contrib(L, ~tail),
            "тест: вклад хвоста MTLR": K.contrib(L, tail & mt), "тест: вклад хвоста прочих": K.contrib(L, tail & ~mt),
            "тест: М17 без MTLR": m16(L), "тест: М17 MTLR": float(L[mt]["L"].mean())}


def tickers(base: list, cand: list, name: str) -> pd.DataFrame:
    tb, tc = K.losses(base, "F").groupby("ticker")["L"].mean(), K.losses(cand, "G").groupby("ticker")["L"].mean()
    return pd.DataFrame({"ступень": name, "бумага": tb.index, "QLIKE база": tb.to_numpy(), "QLIKE ступень": tc.to_numpy(),
                         "эффект, %": (100.0 * (1.0 - tc / tb)).to_numpy()})


def by_year(base: list, cand: list, par: list, name: str) -> pd.DataFrame:
    """Риск для full по годам dev: доля изменённых строк, средний множитель, |ln G/F|, среднее параметра (по зёрнам), эффект года."""
    rows = []
    yr = base[0]["date"].dt.year.to_numpy()
    Lb, Lc = K.losses(base, "F"), K.losses(cand, "G")
    yb, yc = year_m17(Lb), year_m17(Lc)
    for y in YEARS:
        m = yr == y
        ch, lr = _lr(cand, m)
        r = {"ступень": name, "год": y, "доля строк меняет": float(ch.mean()), "ср. множитель G/F (все)": float(np.exp(lr.mean())),
             "ср. множитель G/F (изменённые)": float(np.exp(lr[ch].mean())) if ch.any() else 1.0, "ср. |ln G/F|": float(np.abs(lr).mean()),
             "эффект года, %": eff(yc[y], yb[y])}
        for k in par[0]:
            r[f"параметр {k} (среднее)"] = float(np.mean([p[k][m].mean() for p in par]))
        rows.append(r)
    return pd.DataFrame(rows)
