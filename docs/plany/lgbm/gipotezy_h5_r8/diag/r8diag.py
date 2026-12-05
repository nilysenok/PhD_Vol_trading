"""В17-H5T: диагностика признаков на dev (PORYADOK.md, раздел «Диагностика»). Ошибка e = ln(RV/G) `H5-7.SREZ`, средняя по зёрнам."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as ss

import r8feat as FT
import r8lib as L8
from r2lib import K

YEARS = (2017, 2018, 2019, 2020, 2021)
Q_FROM, Q_TO = pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31")
EX_FROM, EX_TO = pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30")
WORST = 0.01


def frame(G7: list, Zt: pd.DataFrame) -> pd.DataFrame:
    Lr = K.losses(G7, "G")
    m = Lr.merge(Zt, on=["date", "ticker"], how="left", validate="one_to_one")
    m["et"] = m["e"] - m.groupby("date")["e"].transform("mean")
    m["code"] = np.unique(m["date"].to_numpy(), return_inverse=True)[1]
    m["block"] = m["code"] // L8.BLOCK
    m["year"] = m["date"].dt.year
    m["ex"] = ~((pd.to_datetime(m["tp"]) >= EX_FROM) & (pd.to_datetime(m["tp"]) <= EX_TO))
    return m


def _slope(d: pd.DataFrame, c: str) -> tuple:
    s = d[d[c].notna()]
    if len(s) < 50:
        return np.nan, np.nan, 0
    b, t = L8.ols_cluster(s["et"].to_numpy(), s[[c]].to_numpy(float), s["block"].to_numpy())
    return float(b[0]), float(t[0]), len(s)


def _worst(d: pd.DataFrame, q: np.ndarray) -> dict:
    """1 % худших строк d по L: доли в Q1 и Q5 против долей всех строк d; биномиальный p (двусторонний)."""
    n = int(np.ceil(WORST * len(d)))
    w = np.argsort(-d["L"].to_numpy(), kind="stable")[:n]
    out = {"n худших": n}
    for k in (1, 5):
        base = float((q == k).mean())
        hit = int((q[w] == k).sum())
        out[f"доля всех в Q{k}"] = base
        out[f"доля худших в Q{k}"] = hit / n
        out[f"p Q{k}"] = float(ss.binomtest(hit, n, base).pvalue) if 0 < base < 1 else np.nan
    out["доля худших без признака"] = float((q[w] == 0).mean())
    return out


def diag_features(M: pd.DataFrame, Zt: pd.DataFrame) -> tuple:
    rows, qrows = [], []
    for c in FT.NAMES:
        zc = "zt_" + c
        b, t, n = _slope(M, zc)
        r = {"признак": c, "группа": FT.GROUP[c], "строк с признаком": n, "доля строк без признака": float(M[zc].isna().mean()),
             "наклон": b, "t (кластеры 22)": t, "p": float(2 * ss.norm.sf(abs(t)))}
        ys = {}
        for y in YEARS:
            by, ty, _ = _slope(M[M["year"] == y], zc)
            ys[y] = by
            r[f"наклон {y}"], r[f"t {y}"] = by, ty
        r["лет со знаком общего"] = int(sum(np.sign(v) == np.sign(b) for v in ys.values() if np.isfinite(v)))
        bx, tx, _ = _slope(M[M["ex"]], zc)
        r["наклон вне 2020-02…04"], r["t вне 2020-02…04"] = bx, tx
        ref = Zt.loc[(Zt["date"] >= Q_FROM) & (Zt["date"] <= Q_TO), zc].dropna()
        edges = np.quantile(ref.to_numpy(), [0.2, 0.4, 0.6, 0.8])
        z = M[zc].to_numpy(float)
        q = np.where(np.isfinite(z), np.searchsorted(edges, np.nan_to_num(z), side="right") + 1, 0)
        r["границ: строк 2015–2016"] = len(ref)
        for k in range(1, 6):
            s = q == k
            qrows.append({"признак": c, "квинтиль": k, "доля строк dev": float(s.mean()), "средняя e": float(M["e"][s].mean()),
                          "средняя ẽ": float(M["et"][s].mean()), "средняя L": float(M["L"][s].mean()),
                          "средняя L вне 2020-02…04": float(M["L"][s & M["ex"].to_numpy()].mean())})
        r |= _worst(M, q)
        ex = M["ex"].to_numpy()
        r |= {k + " (вне 2020-02…04)": v for k, v in _worst(M[ex].reset_index(drop=True), q[ex]).items()}
        risky = 5 if b > 0 else 1
        r["рисковый квинтиль"] = f"Q{risky}"
        r["доля худших в рисковом"] = r[f"доля худших в Q{risky}"]
        r["доля худших в рисковом (вне 2020-02…04)"] = r[f"доля худших в Q{risky} (вне 2020-02…04)"]
        r["устойчивая связь"] = bool(r["лет со знаком общего"] >= 4 and abs(t) >= 2)
        rows.append(r)
    T = pd.DataFrame(rows)
    T["p Холм (13)"] = holm(T["p"].to_numpy())
    return T, pd.DataFrame(qrows)


def holm(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1.0)
    return out


def diag_tickers(M: pd.DataFrame) -> tuple:
    """(д): средняя ẽ бумаги по годам и доля строк e > 1; ранговая корреляция бумаг год к году."""
    A = M.groupby(["ticker", "year"])["et"].mean().unstack()
    S = M.assign(sp=(M["e"] > 1.0).astype(float)).groupby(["ticker", "year"])["sp"].mean().unstack()
    rows = []
    for a, b in zip(YEARS[:-1], YEARS[1:]):
        rows.append({"годы": f"{a}→{b}", "ранг. корр. средней ẽ": float(ss.spearmanr(A[a], A[b])[0]),
                     "ранг. корр. доли e > 1": float(ss.spearmanr(S[a], S[b])[0])})
    T = A.add_prefix("ẽ ").join(S.add_prefix("доля e>1 ")).reset_index()
    return T, pd.DataFrame(rows)
