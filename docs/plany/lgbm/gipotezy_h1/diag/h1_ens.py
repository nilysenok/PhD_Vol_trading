"""В1-H1, диагностика dev (сохранённые ряды, без обучения): ансамбль F2f × TR и поведение вне диапазона обучения. Не выбор.

Вызывается из `h1_diag.py` (compute); сам ничего не пишет. Только dev: ряды `T3c10.TR` (dev), `KAL.HARJ.KL1.dev`, панель ≤ 2021-12-31.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-10  # как models_v2/gl3v/t3/core.py:30


def tr_k1p(D) -> pd.DataFrame:
    """ln прогноза TR с поправкой K1p (c_Y = exp(s²/2), s² — дисперсия ln-остатков ES-блока шага Y−1; 2017: c = 1) — формула `t3/post.py:34-36`."""
    acc = None
    for s in D.SEEDS:
        fc = pd.read_parquet(D._guard(D.G / f"T3/T3c10.TR.h1.s{s}.parquet"))
        es = pd.read_parquet(D._guard(D.G / f"T3/T3c10.TR.h1.es.s{s}.parquet"))
        if pd.to_datetime(fc["date"]).max() > D.DEV_END or pd.to_datetime(es["date"]).max() > D.DEV_END:
            raise RuntimeError("TR: даты > 2021-12-31")
        r = np.log(es["rv"] + EPS) - np.log(es["f_es"])
        c = {int(Y) + 1: float(np.exp(r[es["step"] == Y].var(ddof=1) / 2)) for Y in sorted(es["step"].unique())}
        fc = fc.sort_values(["ticker", "date"]).reset_index(drop=True)
        lf = np.log(fc["f"].to_numpy(float)) + np.log(pd.to_datetime(fc["date"]).dt.year.map(lambda y: c.get(int(y), 1.0)).to_numpy(float))
        cur = fc[["date", "ticker"]].assign(lt=lf)
        acc = cur if acc is None else acc.assign(lt=acc["lt"] + cur["lt"])
    acc["lt"] = acc["lt"] / len(D.SEEDS)
    acc["date"] = pd.to_datetime(acc["date"])
    return acc


def _row(D, df, name, lf_new) -> dict:
    e0 = df["e"].to_numpy()
    e1 = np.log(df["rv"].to_numpy(float)) - lf_new
    l0, l1 = D.qlike_e(e0), D.qlike_e(e1)
    by = {Y: (1 - D.m17(df, l1, [Y]) / D.m17(df, l0, [Y])) * 100 for Y in D.YEARS}
    t0 = pd.Series(l0).groupby(df["ticker"].to_numpy()).mean()
    t1 = pd.Series(l1).groupby(df["ticker"].to_numpy()).mean()
    return {"series": name, "m17_dev": D.m17(df, l1), "gain_m17_dev_pct": (1 - D.m17(df, l1) / D.m17(df, l0)) * 100,
            **{f"gain_{Y}_pct": by[Y] for Y in D.YEARS}, "years_better_of5": int(sum(v > 0 for v in by.values())),
            "worst_year_pct": min(by.values()), "tickers_better": int((t1 < t0).sum()), "p_nw": D.nw_p(df, l0 - l1)}


def ens(D, df: pd.DataFrame) -> pd.DataFrame:
    """М17 dev: F2f, TR + K1p и геометрические смеси (вес TR 0,25 / 0,5 / 0,75). Обучений 0: оба ряда сохранены."""
    t = df[["date", "ticker"]].merge(tr_k1p(D), on=["date", "ticker"], how="left", validate="one_to_one")
    if t["lt"].isna().any():
        raise RuntimeError("TR: нет строк")
    lf, lt = df["lf"].to_numpy(), t["lt"].to_numpy()
    rows = [_row(D, df, "F2f (база)", lf), _row(D, df, "TR + K1p", lt)]
    for w in (0.25, 0.5, 0.75):
        rows.append(_row(D, df, f"геом. смесь: вес TR {w}", (1 - w) * lf + w * lt))
    return pd.DataFrame(rows)


def extrap(D, df: pd.DataFrame) -> pd.DataFrame:
    """Строки, где RV дня t выше квантилей RV обучения шага (пул бумаг, даты ≤ 31.12.(Y−2)): остаток F2f и HAR-J. Деревья не экстраполируют."""
    pn = D.data.load("dev", "diss")[["date", "ticker", "rv"]]
    h = D._series(D.SERIES["m_harj"]).rename(columns={"lf": "lh"})
    d = df[["date", "ticker", "year", "rv", "rv_d0", "lf", "e"]].merge(h[["date", "ticker", "lh"]], on=["date", "ticker"], how="left", validate="one_to_one")
    d["eh"] = np.log(d["rv"]) - d["lh"]
    q = {}
    for Y in D.YEARS:
        tr = pn.loc[(pn["date"] <= pd.Timestamp(Y - 2, 12, 31)) & (pn["rv"] > 0), "rv"].to_numpy(float)
        q[Y] = (np.quantile(tr, 0.99), np.quantile(tr, 0.999), tr.max())
    q99, q999, qmax = (d["year"].map(lambda y, i=i: q[int(y)][i]).to_numpy(float) for i in range(3))
    x = d["rv_d0"].to_numpy(float)
    crisis = ((d["date"] >= "2020-02-01") & (d["date"] <= "2020-04-30")).to_numpy()
    bins = {"все строки": np.ones(len(d), bool), "RV_t ≤ q99 обучения": x <= q99, "q99 < RV_t ≤ q99,9": (x > q99) & (x <= q999),
            "RV_t > q99,9 обучения": x > q999, "RV_t > максимума обучения": x > qmax, "кризис 2020-02…04": crisis,
            "кризис 2020-02…04 и RV_t > q99": crisis & (x > q99)}
    lf, lhh = D.qlike_e(d["e"].to_numpy()), D.qlike_e(d["eh"].to_numpy())
    tot = lf.sum()
    rows = []
    for name, m in bins.items():
        n = int(m.sum())
        rows.append({"bin": name, "n": n, "share_rows_pct": n / len(d) * 100,
                     "mean_e_F2f": float(d["e"][m].mean()) if n else np.nan, "mean_e_HARJ": float(d["eh"][m].mean()) if n else np.nan,
                     "qlike_F2f": float(lf[m].mean()) if n else np.nan, "qlike_HARJ": float(lhh[m].mean()) if n else np.nan,
                     "share_loss_F2f_pct": float(lf[m].sum() / tot * 100)})
    return pd.DataFrame(rows)
