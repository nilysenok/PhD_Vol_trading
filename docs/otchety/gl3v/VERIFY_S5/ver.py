"""VERIFY_S5: независимая сверка T1S5.h1.Z.K1E1. Свой код, модули gl3v/t1s5 не импортируются.
Данные: moex_volatility/data/features/features_all.parquet (rv, jump), даты <= 2026-02-27 (в файле до 2026-02-03).
Запуск: python3 -W ignore ver.py
"""
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
R = HERE.parents[3]
G = R / "data/regen/gl3v"
CUT = {"dev": pd.Timestamp("2021-12-31"), "full": pd.Timestamp("2026-02-27")}
EPS = 1e-10
YEARS = {"dev": range(2017, 2022), "full": range(2017, 2026)}
STEPS = {"dev": range(2017, 2022), "full": range(2017, 2027)}

RAW = pd.read_parquet(R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv", "jump"],
                      filters=[("date", "<=", CUT["full"])])
RAW["date"] = pd.to_datetime(RAW["date"])
RAW = RAW.sort_values(["ticker", "date"]).reset_index(drop=True)


def lg(a):
    return np.log(np.clip(np.asarray(a, float), EPS, None))


def panel(scope, ffill=True):
    p = RAW[RAW["date"] <= CUT[scope]].copy().reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    s = p["rv"].where(p["rv"] > 0) if ffill else p["rv"]
    if ffill:
        s = s.groupby(p["ticker"], sort=False).ffill()
    gs = s.groupby(p["ticker"], sort=False)
    p["d"] = s
    p["w"] = gs.transform(lambda x: x.rolling(5).mean())
    p["m"] = gs.transform(lambda x: x.rolling(22).mean())
    p["y"] = g["rv"].shift(-1)
    p["tp"] = g["date"].shift(-1)
    p["ok"] = np.isfinite(p[["d", "w", "m"]].to_numpy()).all(axis=1)
    p["x_d"] = lg(p["d"])
    p["x_w"] = lg(p["w"])
    p["x_m"] = lg(p["m"])
    p["x_j"] = lg(p["jump"])
    return p


def ols(X, y):
    Z = np.column_stack([X, np.ones(len(X))])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return b


def anchor(y, k=2):
    return y if y < 2017 else 2017 + k * ((min(y, 2025) - 2017) // k)


def cols(p, mode):
    if mode == "wm":
        return np.column_stack([p["x_d"], p["x_w"] + p["x_m"], p["x_j"]])
    if mode == "w_only":
        return np.column_stack([p["x_d"], p["x_w"], p["x_j"]])
    if mode == "nojump":
        return np.column_stack([p["x_d"], p["x_w"] + p["x_m"]])
    raise ValueError(mode)


def forecast(scope, mode="wm", ffill=True, s2_all=False, future=False, pan=None, k=2):
    """Возвращает кадр пар (date,ticker,rv,tp,lnf,f,anchor,s2,n_train,max_tp_train)."""
    p = panel(scope, ffill) if pan is None else pan
    X = cols(p, mode)
    pr = p[p["y"].notna()].copy()
    ix = pr.index.to_numpy()
    yr = p["date"].dt.year.to_numpy()
    out, cache = [], {}
    for yv in STEPS[scope]:
        a = anchor(yv, k)
        if a not in cache:
            lim = a + 1 if future else a - 2          # обучение: год даты t <= a-2 (т.е. t+ в пределах 31.12.(a-2) + 1 сессия)
            tr = ix[(yr[ix] <= lim) & p.loc[ix, "ok"].to_numpy()]
            if s2_all:
                all_ = ix[p.loc[ix, "ok"].to_numpy()]
            yt = np.log(p.loc[tr, "y"].to_numpy() + EPS)
            b = ols(X[tr], yt)
            res = yt - np.column_stack([X[tr], np.ones(len(tr))]) @ b
            npar = X.shape[1] + 1
            s2 = float((res ** 2).sum() / (len(tr) - npar))
            if s2_all:
                ya = np.log(p.loc[all_, "y"].to_numpy() + EPS)
                ra = ya - np.column_stack([X[all_], np.ones(len(all_))]) @ b
                s2 = float((ra ** 2).sum() / (len(all_) - npar))
            cache[a] = (b, s2, len(tr), p.loc[tr, "tp"].max())
        b, s2, n, mtp = cache[a]
        te = ix[(yr[ix] == yv) & (p.loc[ix, "date"].to_numpy() >= np.datetime64("2017-01-01"))]
        assert p.loc[te, "ok"].all()
        lnf = np.column_stack([X[te], np.ones(len(te))]) @ b + s2 / 2
        out.append(pd.DataFrame({"date": p.loc[te, "date"].to_numpy(), "ticker": p.loc[te, "ticker"].to_numpy(),
                                 "rv": p.loc[te, "y"].to_numpy(), "tp": p.loc[te, "tp"].to_numpy(), "lnf": lnf,
                                 "anchor": a, "s2": s2, "n_train": n, "max_tp_train": mtp,
                                 "beta_d": b[0], "beta_wm": b[1], "gamma": b[2] if len(b) == 4 else np.nan}))
    d = pd.concat(out, ignore_index=True)
    d["f"] = np.exp(d["lnf"])
    return d


def strict_keys(scope):
    p = panel(scope)
    q = p[p["y"].notna() & (p["y"] > 0) & (p["date"].dt.year >= 2017) & (p["tp"] <= CUT[scope])]
    return pd.MultiIndex.from_frame(q[["date", "ticker"]])


def qlike(rv, f):
    r = rv / f
    return r - np.log(r) - 1.0


def loss_table(frames, scope, names):
    """Общие ключи (rv>0, окно scope, строгое t+ <= cut для dev); потери QLIKE."""
    base = None
    for n, d in zip(names, frames):
        d = d[d["rv"] > 0]
        k = pd.MultiIndex.from_frame(d[["date", "ticker"]])
        base = k if base is None else base.intersection(k)
    out = None
    for n, d in zip(names, frames):
        e = d.set_index(["date", "ticker"]).loc[base, ["rv", "f"]]
        e[n] = qlike(e["rv"], e["f"])
        e = e[[n]] if out is not None else e[["rv", n]]
        out = e if out is None else out.join(e)
    L = out.reset_index()
    L["year"] = L["date"].dt.year
    return L[L["year"].isin(list(YEARS[scope]))].reset_index(drop=True)


def m17(L, col):
    return float(L.groupby("ticker")[col].mean().mean()), L.groupby("ticker").ngroups


def read_series(path):
    d = pd.read_parquet(G / path)
    d["date"] = pd.to_datetime(d["date"])
    fc = "f" if "f" in d.columns else "f_s0"
    return d.rename(columns={fc: "f"})[["date", "ticker", "rv", "f"]]


def boot(L, a, b, B=2000, seed=2811, block=22):
    """Свой стационарный блочный бутстрап (Политис-Романо, циркулярный) по датам. Λ* = 100(М17_a*/М17_b* - 1)."""
    dates = np.sort(L["date"].unique())
    tk = np.sort(L["ticker"].unique())
    r = np.searchsorted(dates, L["date"].to_numpy())
    c = np.searchsorted(tk, L["ticker"].to_numpy())
    T = len(dates)
    A = np.zeros((T, len(tk)))
    Bm = np.zeros((T, len(tk)))
    P = np.zeros((T, len(tk)))
    A[r, c] = L[a].to_numpy()
    Bm[r, c] = L[b].to_numpy()
    P[r, c] = 1.0
    rng = np.random.default_rng(seed)
    lam = np.empty(B)
    for i in range(B):
        pos = np.arange(T)
        newb = rng.random(T) < 1.0 / block
        newb[0] = True
        st = rng.integers(T, size=T)
        last = np.maximum.accumulate(np.where(newb, pos, 0))
        idx = (st[last] + pos - last) % T
        w = np.bincount(idx, minlength=T).astype(float)
        cnt = w @ P
        qa, qb = (w @ A) / cnt, (w @ Bm) / cnt
        lam[i] = 100.0 * (qa.mean() / qb.mean() - 1.0)
    return lam


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    log = []

    def pr(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        log.append(s)

    AUTH = {"dev": read_series("T1/T1s5.Z.K1E1.KL0.dev.h1.parquet"), "full": read_series("T1/T1s5.Z.K1E1.KL0.full.h1.parquet")}
    EXACT = {"dev": read_series("KAL/KAL.HARJ.KL1.dev.h1.parquet"), "full": read_series("KAL/KAL.HARJ.KL1.full.h1.parquet")}
    res = {}
    for scope in ("dev", "full"):
        pr(f"=== {scope} ===")
        for ff in (True, False):
            mine = forecast(scope, ffill=ff)
            m = mine.merge(AUTH[scope].rename(columns={"f": "fa", "rv": "rva"}), on=["date", "ticker"], how="outer", indicator=True)
            both = m[m["_merge"] == "both"]
            dl = np.abs(np.log(both["f"]) - np.log(both["fa"]))
            pr(f"ffill_rv<=0={ff}: строк мои {len(mine)}, автор {len(AUTH[scope])}, общих {len(both)}, только мои {(m['_merge']=='left_only').sum()}, только автора {(m['_merge']=='right_only').sum()}; max|dlnF| {dl.max():.3e}, n(>1e-9) {(dl>1e-9).sum()}, max|rv-rv_a| {np.abs(both['rv']-both['rva']).max():.3e}")
            if ff:
                res[scope] = mine
        mine = res[scope]
        L = loss_table([mine, AUTH[scope], EXACT[scope]], scope, ["mine", "auth", "exact"])
        if scope == "dev":
            keys = strict_keys("dev")
            L = L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(keys)].reset_index(drop=True)
        for n in ("mine", "auth", "exact"):
            v, nt = m17(L, n)
            pr(f"M17 {scope} {n}: {v!r} (бумаг {nt}, строк {len(L)})")
        L.to_pickle(HERE / f"L_{scope}.pkl")
        mine.to_parquet(HERE / f"mine_Z.K1E1_{scope}.parquet", index=False)
        if scope == "dev":
            lam = 100 * (m17(L, "mine")[0] / m17(L, "exact")[0] - 1)
            pr(f"потеря (42) моя ряд против exact: {lam!r} %; авторский ряд: {100*(m17(L,'auth')[0]/m17(L,'exact')[0]-1)!r} %")
    (HERE / "ver_log.txt").write_text("\n".join(log), encoding="utf-8")
