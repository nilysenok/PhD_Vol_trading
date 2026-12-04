"""Независимый код проверки VERIFY_TIK_T13: панель из снимка матрицы, окна, опора HAR, ячейка T12_13_a. Не импортирует xgbtik.
Правила — только из карточки (docs/plany/xgb/tik/KARTOCHKA_STUPENEJ.md п. 0, записи Т13, Т12). Строки после 31.12.2025 не читаются."""
import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
MAT = R / "data/regen/gl3v/XGBTIK/matrica_234.parquet"
CELLS = R / "data/regen/gl3v/XGBTIK/cells"
DOC = R / "docs/plany/xgb/tik"
LAST = pd.Timestamp("2025-12-31")
OWN23 = ["rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv", "jump", "rskew", "rkurt",
         "rv_annualized", "bv_annualized", "jump_annualized", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22"]
HAR = ["rv_d", "rv_w", "rv_m"]
NS = (500, 750, 1000, 1500, 2000)
EPS = 1e-10
FIXED = dict(objective="reg:squarederror", gamma=0.0, max_bin=256, tree_method="hist", seed=42)
GP = ["max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda"]
TK = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
RANGES = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9),
          "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50), "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}


def panel(cols=None, transform=None):
    """Панель из снимка: свои цели y{h}, tp{h} (сдвиг rv и date внутри бумаги) — НЕ берутся из снимка."""
    cols = cols or OWN23
    a = pd.read_parquet(MAT, columns=["date", "ticker"] + cols, filters=[("date", "<=", LAST)])
    a["date"] = pd.to_datetime(a["date"])
    a = a.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert a["date"].max() < LAST
    if transform is not None:
        a = transform(a)
    g = a.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        a[f"y{h}"] = g["rv"].shift(-h)
        a[f"tp{h}"] = g["date"].shift(-h)
    return a


def j1(y):
    return pd.Timestamp(year=y, month=1, day=1)


def windows(df, h, Y):
    d, t = df["date"], df[f"tp{h}"]
    tune = t < j1(Y - 1)
    val = (d >= j1(Y - 1)) & (d < j1(Y)) & (t < j1(Y))
    fin = t < j1(Y)
    te = (d >= j1(Y)) & (d < j1(Y + 1))
    return tune.to_numpy(), val.to_numpy(), fin.to_numpy(), te.to_numpy()


def har_fit(d, y, mask):
    """МНК через нормальные уравнения (иной путь, чем lstsq автора): коэффициенты [1, ln rv_d, ln rv_w, ln rv_m]."""
    x = d[HAR].to_numpy(float)
    ok = np.isfinite(x).all(1) & (x > 0).all(1) & mask
    if ok.sum() < 10:
        return None, int(ok.sum())
    X = np.column_stack([np.ones(ok.sum()), np.log(x[ok])])
    return np.linalg.solve(X.T @ X, X.T @ y[ok]), int(ok.sum())


def har_pred(d, coef, fb):
    x = d[HAR].to_numpy(float)
    ok = np.isfinite(x).all(1) & (x > 0).all(1)
    out = np.full(len(d), float(fb))
    if coef is not None:
        out[ok] = np.column_stack([np.ones(ok.sum()), np.log(x[ok])]) @ coef
    return out


def qlike(rv, yh):
    ok = rv > 0
    r = rv[ok] / np.clip(np.exp(yh[ok].astype(float)), EPS, None)
    return float(np.mean(r - np.log(r) - 1))


def var1(rv, y, yh):
    ok = rv > 0
    return float(np.var((y - yh.astype(float))[ok], ddof=1))


def fit_xgb(p, d, n):
    return xgb.train({**FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}, d, num_boost_round=n)


def dmat(x, y=None, bm=None):
    return xgb.DMatrix(x, label=y, base_margin=bm, missing=np.nan)


def setka(name):
    s = pd.read_csv(DOC / name)
    return [dict(r) for r in s[GP].to_dict("records")]


def prep(df, ticker, h):
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()].reset_index(drop=True)
    rv = d[f"y{h}"].to_numpy(float)
    return d, rv, np.log(rv + EPS)


def stored(stage, t, h, Y):
    js = json.loads((CELLS / stage / f"{t}_h{h}_{Y}.json").read_text())
    return pd.read_parquet(CELLS / stage / f"{t}_h{h}_{Y}.parquet"), js


def refit_cell(df, t, h, Y, grid, pt, n, cols=OWN23, mode="margin"):
    """Итоговая ячейка T12_13_a моим кодом: опора на fin, деревья на 23 признаках, s²-обуч; s²-вал — модель без года Y-1."""
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    X = lambda m: d.loc[m, cols].to_numpy(np.float32)
    cf, nf = har_fit(d, y, fin)
    fbf = float(np.mean(y[fin]))
    ct, nt = har_fit(d, y, tr)
    fbt = float(np.mean(y[tr]))
    bf, bt = har_pred(d, cf, fbf), har_pred(d, ct, fbt)
    if mode == "margin":
        mdl = fit_xgb(grid[pt], dmat(X(fin), y[fin], bf[fin]), n)
        yfin = mdl.predict(dmat(X(fin), bm=bf[fin]))
        yte = mdl.predict(dmat(X(te), bm=bf[te]))
        mv = fit_xgb(grid[pt], dmat(X(tr), y[tr], bt[tr]), n)
        yva = mv.predict(dmat(X(va), bm=bt[va]))
    else:  # цель-остаток, без base_margin
        mdl = fit_xgb(grid[pt], dmat(X(fin), y[fin] - bf[fin]), n)
        yfin = mdl.predict(dmat(X(fin))) + bf[fin]
        yte = mdl.predict(dmat(X(te))) + bf[te]
        mv = fit_xgb(grid[pt], dmat(X(tr), y[tr] - bt[tr]), n)
        yva = mv.predict(dmat(X(va))) + bt[va]
    return dict(d=d, te=te, yhat=yte.astype(float), s2_tr=var1(rv[fin], y[fin], yfin), s2_val=var1(rv[va], y[va], yva),
                har_final=cf, har_tune=ct, n_fin_har=nf, n_tune_har=nt, base_te=bf[te], fb_final=fbf, fb_tune=fbt,
                masks=(tr, va, fin, te), rv=rv, y=y)
