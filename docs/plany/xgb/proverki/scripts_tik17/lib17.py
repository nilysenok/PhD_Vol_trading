"""Независимый код проверки VERIFY_TIK_T17: панель из снимка матрицы, компоненты дня t (d0, w0, m0, sn0, v0), опора МНК, окна, ячейки T12_17o / T12_16s.
Не импортирует xgbtik. Правила — из KARTOCHKA_STUPENEJ.md (раздел 0; записи Т5, Т12, Т15, «до счёта круга 4», «до счёта круга 5 (Т17)», X-013). Строки после 31.12.2025 не читаются.
Основа — lib16.py (проверка T16); добавлено: v0 и вариант опоры 'o'. Окна — срезы numpy по позициям бумаги; МНК — нормальные уравнения (solve), не lstsq."""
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
TREE_COLS = OWN23 + ["w0", "m0"]  # 25 входов (и у T12_17o, и у T12_16s)
NS = (500, 750, 1000, 1500, 2000)
EPS = 1e-10
FIXED = dict(objective="reg:squarederror", gamma=0.0, max_bin=256, tree_method="hist", seed=42)
GP = ["max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda"]
TK = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
RANGES = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9),
          "colsample_bytree": (0.5, 0.8), "min_child_weight": (5, 50), "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}
MIN_ROWS = 10
SRC = {"T12_17o": "T17o_5", "T12_16s": "T16s_5"}
VAR = {"T12_17o": "o", "T12_16s": "s"}
TGT_FULL = {1: 0.390, 5: 0.930, 22: 1.100}
TGT_2019 = {1: 0.270, 5: 0.385, 22: 0.459}


def _win_mean(x, w, include_t=True):
    """Среднее конечных значений за последние w позиций (с текущей, если include_t), не меньше одного дня; иначе NaN."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        lo, hi = (max(0, i - w + 1), i + 1) if include_t else (max(0, i - w), i)
        v = x[lo:hi]
        v = v[np.isfinite(v)]
        if len(v):
            out[i] = v.mean()
    return out


def comps(a, vol_days=22, vol_include_t=True, vol_shift=0):
    """d0 = rv_t; w0, m0 — среднее rv за 5 / 22 дня (с днём t); sn0 = rsv_neg_t / rv_t (иначе 0,5);
    v0 = ln(volume_t) − ln(среднее volume дней t−21…t своей бумаги), при volume ≤ 0 / пропуске / среднем ≤ 0 — 0.
    Параметры vol_* — только для проверки чувствительности (по умолчанию — правило карточки). a отсортирована по (ticker, date)."""
    for c in ("d0", "w0", "m0", "sn0", "v0"):
        a[c] = np.nan
    for _, idx in a.groupby("ticker", sort=False).indices.items():
        rv = a["rv"].to_numpy(float)[idx]
        neg = a["rsv_neg"].to_numpy(float)[idx]
        vol = a["volume"].to_numpy(float)[idx]
        ok = np.isfinite(rv) & (rv > 0) & np.isfinite(neg)
        with np.errstate(all="ignore"):
            sn = np.where(ok, neg / np.where(ok, rv, 1.0), 0.5)
        sn = np.where(np.isfinite(sn), sn, 0.5)
        vm = _win_mean(vol, vol_days, vol_include_t)
        vt = np.roll(vol, -vol_shift) if vol_shift else vol
        if vol_shift:
            vt[-vol_shift:] = np.nan
        okv = np.isfinite(vt) & (vt > 0) & np.isfinite(vm) & (vm > 0)
        with np.errstate(all="ignore"):
            v0 = np.where(okv, np.log(np.where(okv, vt, 1.0)) - np.log(np.where(okv, vm, 1.0)), 0.0)
        for c, v in (("d0", rv), ("w0", _win_mean(rv, 5)), ("m0", _win_mean(rv, 22)), ("sn0", sn), ("v0", v0)):
            a.iloc[idx, a.columns.get_loc(c)] = v
    return a


def panel(cols=None, transform=None, **kw):
    """Панель из снимка: цели y{h}, tp{h} — свои (сдвиг rv и date внутри бумаги); компоненты — после transform (шум в тестах «будущее не влияет»)."""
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
    return comps(a, **kw)


def j1(y):
    return pd.Timestamp(year=y, month=1, day=1)


def windows(df, h, Y):
    d, t = df["date"], df[f"tp{h}"]
    tune = t < j1(Y - 1)
    val = (d >= j1(Y - 1)) & (d < j1(Y)) & (t < j1(Y))
    fin = t < j1(Y)
    te = (d >= j1(Y)) & (d < j1(Y + 1))
    return tune.to_numpy(), val.to_numpy(), fin.to_numpy(), te.to_numpy()


def _usable(d, var):
    x = d[["d0", "w0", "m0"]].to_numpy(float)
    ok = np.isfinite(x).all(1) & (x > 0).all(1)
    if var in ("s", "o"):
        ok &= np.isfinite(d["sn0"].to_numpy(float))
    return ok


def _design(d, var):
    x = d[["d0", "w0", "m0"]].to_numpy(float)
    ok = _usable(d, var)
    cols = [np.ones(len(d))] + [np.log(np.where(ok, x[:, i], 1.0)) for i in range(3)]
    if var in ("s", "o"):
        cols.append(np.where(ok, d["sn0"].to_numpy(float), 0.0))
    if var == "o":
        cols.append(np.where(ok, d["v0"].to_numpy(float), 0.0))
    return np.column_stack(cols), ok


def fit_base(d, y, mask, var):
    """МНК (нормальные уравнения) по пригодным строкам маски; (коэффициенты | None, число строк)."""
    dm = d[mask]
    X, ok = _design(dm, var)
    if ok.sum() < MIN_ROWS:
        return None, int(ok.sum())
    X, yy = X[ok], np.asarray(y)[mask][ok]
    return np.linalg.solve(X.T @ X, X.T @ yy), int(ok.sum())


def pred_base(d, coef, fb, var):
    X, ok = _design(d, var)
    out = np.full(len(d), float(fb))
    if coef is not None:
        out[ok] = X[ok] @ coef
    return out


def qlike(rv, yh):
    ok = rv > 0
    r = rv[ok] / np.clip(np.exp(np.asarray(yh, float)[ok]), EPS, None)
    return float(np.mean(r - np.log(r) - 1))


def var1(rv, y, yh):
    ok = rv > 0
    return float(np.var((y - np.asarray(yh, float))[ok], ddof=1))


def fit_xgb(p, d, n):
    return xgb.train({**FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}, d, num_boost_round=n)


def dmat(x, y=None, bm=None):
    return xgb.DMatrix(x, label=y, base_margin=bm, missing=np.nan)


def setka(name="SETKA_T5.csv"):
    s = pd.read_csv(DOC / name)
    return [dict(r) for r in s[GP].to_dict("records")]


def prep(df, ticker, h):
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()].reset_index(drop=True)
    rv = d[f"y{h}"].to_numpy(float)
    return d, rv, np.log(rv + EPS)


def stored(stage, t, h, Y):
    js = json.loads((CELLS / stage / f"{t}_h{h}_{Y}.json").read_text())
    return pd.read_parquet(CELLS / stage / f"{t}_h{h}_{Y}.parquet"), js


def poison_fn(since, cols=None):
    """Шум с даты since: rv, rsv_*, volume — положительный логнормальный; прочие признаки — нормальный с большим масштабом."""
    cols = cols or OWN23

    def tr(a):
        rng = np.random.default_rng(123)
        m = (a["date"] >= since).to_numpy()
        a = a.copy()
        for c in cols:
            if c in ("rv", "rsv_neg", "rsv_pos"):
                a.loc[m, c] = np.exp(rng.normal(-5, 2, m.sum()))
            elif c == "volume":
                a.loc[m, c] = np.exp(rng.normal(14, 2, m.sum()))
            else:
                v = a[c].to_numpy(float)
                a.loc[m, c] = rng.normal(0, 50 * (np.nanstd(v) or 1.0), m.sum())
        return a
    return tr


def refit_cell(df, t, h, Y, grid, pt, n, var):
    """Итоговая ячейка (var='o' — T12_17o, 's' — T12_16s) моим кодом: опора на fin, деревья на 25 входах с base_margin, s²-обуч; s²-вал — модель без года Y−1."""
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    X = lambda m: d.loc[m, TREE_COLS].to_numpy(np.float32)
    cf, nf = fit_base(d, y, fin, var)
    fbf = float(np.mean(y[fin]))
    ct, nt = fit_base(d, y, tr, var)
    fbt = float(np.mean(y[tr]))
    bf, bt = pred_base(d, cf, fbf, var), pred_base(d, ct, fbt, var)
    mdl = fit_xgb(grid[pt], dmat(X(fin), y[fin], bf[fin]), n)
    yfin = mdl.predict(dmat(X(fin), bm=bf[fin]))
    yte = mdl.predict(dmat(X(te), bm=bf[te]))
    mv = fit_xgb(grid[pt], dmat(X(tr), y[tr], bt[tr]), n)
    yva = mv.predict(dmat(X(va), bm=bt[va]))
    return dict(d=d, te=te, yhat=yte.astype(float), s2_tr=var1(rv[fin], y[fin], yfin), s2_val=var1(rv[va], y[va], yva),
                har_final=cf, har_tune=ct, n_fin_har=nf, n_tune_har=nt, base_te=bf[te], fb_final=fbf, fb_tune=fbt,
                masks=(tr, va, fin, te), rv=rv, y=y)
