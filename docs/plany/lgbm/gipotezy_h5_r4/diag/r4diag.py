"""В13-H5R4, п. 1 — диагноз (описательный, ступеней не считает): зависит ли ошибка общего уровня даты e_d от «затишья».

e_d — среднее по бумагам даты d (строки rv > 0) от ln(RV_{t⁺}/G), G — прогноз H5-7, ln-ошибка строки усреднена по зёрнам; L_d — среднее по бумагам ln G
(среднее по зёрнам); Z_d = L_d − LM_W(d); D_d = Z_d − Z̄_d (r4lib.level_dev). Наклон b — МНК e_d на Z_d с константой (и на D_d), t — Ньюи–Уэст, лаг 4.
Знак «затишья»: b < 0 — чем ниже уровень даты относительно долгого уровня рынка, тем сильнее недопрогноз (e > 0).
Справочно (описательно, не гипотеза): короткое затишье рынка X_d = среднее M_t за 5 сессий по d − LM_252(d) — ось «RV рынка упала», а не «прогноз упал».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r4lib as R4
from r4lib import K

YEARS = (2017, 2018, 2019, 2020, 2021)


def nw_slope(x: np.ndarray, y: np.ndarray, lag: int = 4) -> tuple:
    xc = x - x.mean()
    b = float((xc * (y - y.mean())).sum() / (xc * xc).sum())
    u = (y - y.mean()) - b * xc
    g = xc * u
    v = float((g * g).sum())
    for k in range(1, lag + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float((g[k:] * g[:-k]).sum())
    return b, b / (np.sqrt(v) / (xc * xc).sum())


def short_calm(P: pd.DataFrame) -> pd.Series:
    q = P[P["rv"] > 0]
    M = np.log(q["rv"]).groupby(q["date"]).mean().sort_index()
    return M.rolling(5, min_periods=5).mean() - M.rolling(252, min_periods=126).mean()


def date_table(D: dict, W: int) -> pd.DataFrame:
    """По датам d: e_d, L_d, LM, Z, Z̄, D (средние по зёрнам), X (короткое затишье), признаки хвоста 2019 и t⁺ в 2020-02…04."""
    lv = [R4.level_dev(fr, "F", D["LM"][W]) for fr in D["base"]]
    ud = lv[0]["ud"]
    L = K.losses(D["base"], "F")
    L["tail19"], L["covid"] = R4.R.tail_mask(L), R4.covid(L)
    eg = L.groupby("date")
    T = pd.DataFrame({"date": pd.DatetimeIndex(ud)})
    T["e"] = eg["e"].mean().reindex(T["date"]).to_numpy()
    T["n_tp"] = eg["tp"].nunique().reindex(T["date"]).to_numpy()
    T["L"] = np.mean([x["L"] for x in lv], axis=0)
    T["LM"] = D["LM"][W].reindex(T["date"]).to_numpy()
    T["Z"] = np.mean([x["Z"] for x in lv], axis=0)
    T["Zb"] = np.mean([x["Zb"] for x in lv], axis=0)
    T["D"] = np.mean([x["D"] for x in lv], axis=0)
    T["X"] = short_calm(D["P"]).reindex(T["date"]).to_numpy()
    T["tail19"] = eg["tail19"].any().reindex(T["date"]).to_numpy()
    T["covid"] = eg["covid"].any().reindex(T["date"]).to_numpy()
    T["year"] = T["date"].dt.year
    return T


SAMPLES = {"все даты": lambda T: np.ones(len(T), bool), "вне t⁺ 2020-02…04": lambda T: ~T["covid"].to_numpy(),
           "вне хвоста 2019": lambda T: ~T["tail19"].to_numpy(), "вне обоих": lambda T: ~(T["covid"] | T["tail19"]).to_numpy()}


def slopes(T: pd.DataFrame, W, xcol: str = "Z", dcol: str = "D") -> list:
    rows = []
    ok0 = np.isfinite(T[xcol].to_numpy()) & np.isfinite(T["e"].to_numpy()) & np.isfinite(T["Zb"].to_numpy())
    for sn, sf in SAMPLES.items():
        m0 = ok0 & sf(T)
        cur = []
        for y in YEARS + ("все",):
            m = m0 & ((T["year"] == y).to_numpy() if y != "все" else True)
            x, e, d = T[xcol].to_numpy()[m], T["e"].to_numpy()[m], T[dcol].to_numpy()[m]
            b, t = nw_slope(x, e)
            bd, td = nw_slope(d, e)
            cur.append({"окно W": W, "выборка": sn, "год d": y, "дат": int(m.sum()), "наклон e на Z": b, "t NW (Z)": t,
                        "наклон e на D": bd, "t NW (D)": td, "корр(e, Z)": float(np.corrcoef(x, e)[0, 1]),
                        "ср. e": float(e.mean()), "ср. Z": float(x.mean()), "ст. откл. Z": float(x.std()), "ст. откл. D": float(d.std())})
        yr = [r for r in cur if r["год d"] != "все"]
        for r in cur:
            r["лет с наклоном < 0 (Z)"] = int(sum(q["наклон e на Z"] < 0 for q in yr))
            r["лет с наклоном < 0 (D)"] = int(sum(q["наклон e на D"] < 0 for q in yr))
        rows += cur
    return rows


def quintiles(T: pd.DataFrame, W: int) -> pd.DataFrame:
    m = np.isfinite(T["Zb"].to_numpy()) & np.isfinite(T["e"].to_numpy())
    Q = T[m].assign(q=pd.qcut(T.loc[m, "D"], 5, labels=False) + 1)
    out = Q.groupby("q").agg(дат=("e", "size"), ср_D=("D", "mean"), ср_e=("e", "mean"))
    out["ср_e_вне_2020_02_04"] = Q[~Q["covid"]].groupby("q")["e"].mean()
    return out.reset_index().assign(**{"окно W": W})


def run_diag(D: dict) -> dict:
    rows, qs, tails = [], [], []
    for W in (66, 252):
        T = date_table(D, W)
        rows += slopes(T, W)
        qs.append(quintiles(T, W))
        dec = T[(T["date"] >= "2019-12-02") & (T["date"] <= "2019-12-30")]
        rk, rx = T["D"].rank(pct=True), T["X"].rank(pct=True)
        for lab, m in (("хвост 2019 (5 дат)", T["tail19"]), ("декабрь 2019 (все даты)", T["date"].isin(dec["date"]))):
            tails.append({"окно W": W, "даты": lab, "ср. Z": float(T.loc[m, "Z"].mean()), "ср. Z̄": float(T.loc[m, "Zb"].mean()),
                          "ср. D": float(T.loc[m, "D"].mean()), "ранг D среди дат dev (доля ниже)": float(rk[m].mean()), "ср. e": float(T.loc[m, "e"].mean()),
                          "ср. X (5 к 252)": float(T.loc[m, "X"].mean()), "ранг X": float(rx[m].mean())})
        if W == 252:
            rows += slopes(T.assign(Xd=T["X"] - T["X"].expanding().mean()), "X 5/252 (справочно)", "X", "Xd")
            Lr = K.losses(D["base"], "F")
            ed = Lr.groupby("date")["e"].transform("mean")
            share = float(ed.var() / Lr["e"].var())
            multi_tp = int((T["n_tp"] > 1).sum())
    return {"DIAG": pd.DataFrame(rows), "KV": pd.concat(qs), "HV": pd.DataFrame(tails), "share": share, "multi_tp": multi_tp}
