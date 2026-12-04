"""Независимая сборка выборок и ячейки Т3а (проверка VERIFY_TIK). Не импортирует xgbtik; данные — из исходных parquet.
Правила — только из карточки (docs/plany/xgb/tik/KARTOCHKA_STUPENEJ.md п. 0): окна по t⁺, 8 точек x 5 значений деревьев, QLIKE валидации.
Даты прогноза позже 31.12.2025 не читаются (фильтр parquet); QLIKE считается только для якорей <= 2021 (валидация <= 2020)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
OWN = R / "moex_volatility/data/features/features_all.parquet"
PIT = R / "data/regen/features_pit_v3.parquet"
CFG = R / "moex_volatility/data/prepared/config.json"
CELLS = R / "data/regen/gl3v/XGBTIK/cells"
LAST = pd.Timestamp("2025-12-31")
OWN23 = ["rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv", "jump", "rskew", "rkurt",
         "rv_annualized", "bv_annualized", "jump_annualized", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22"]
NS = (500, 750, 1000, 1500, 2000)
EPS = 1e-10
FIXED = dict(objective="reg:squarederror", gamma=0.0, max_bin=256, tree_method="hist", seed=42)
GP = ["max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda"]


def cols234():
    return json.loads(CFG.read_text())["feature_cols"]


def panel(cols, transform=None):
    """Панель (date,ticker,cols,y1,y5,y22,tp1,tp5,tp22): собственные из features_all, прочие из pit_v3; цели из rv features_all.
    transform(a) — необязательная правка сырых таблиц до расчёта целей (для теста «будущее не влияет»)."""
    own_c = [c for c in cols if c in OWN23]
    ext = [c for c in cols if c not in OWN23]
    a = pd.read_parquet(OWN, columns=["date", "ticker"] + sorted(set(own_c + ["rv"])), filters=[("date", "<=", LAST.date())])
    a["date"] = pd.to_datetime(a["date"])
    if ext:
        b = pd.read_parquet(PIT, columns=["date", "ticker"] + ext, filters=[("date", "<=", LAST)])
        b["date"] = pd.to_datetime(b["date"])
        a = a.merge(b, on=["date", "ticker"], how="inner", validate="one_to_one")
    a = a.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert a["date"].max() <= LAST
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
    """Маски: обучение настройки, валидация, итоговое обучение, прогнозный год — по правилам карточки п. 0.4, 0.6."""
    d, t = df["date"], df[f"tp{h}"]
    tune = t < j1(Y - 1)
    val = (d >= j1(Y - 1)) & (d < j1(Y)) & (t < j1(Y))
    fin = t < j1(Y)
    te = (d >= j1(Y)) & (d < j1(Y + 1))
    return tune.to_numpy(), val.to_numpy(), fin.to_numpy(), te.to_numpy()


def qlike(rv, yh):
    ok = rv > 0
    r = rv[ok] / np.clip(np.exp(yh[ok].astype(float)), EPS, None)
    return float(np.mean(r - np.log(r) - 1))


def var1(rv, y, yh):
    ok = rv > 0
    return float(np.var((y - yh.astype(float))[ok], ddof=1))


def dm(x, cols, y=None):
    return xgb.DMatrix(x[cols].to_numpy(np.float32), label=y, missing=np.nan)


def fit(p, d, n):
    return xgb.train({**FIXED, **p, "max_depth": int(p["max_depth"]), "nthread": 1}, d, num_boost_round=n)


def setka(path):
    s = pd.read_csv(path)
    return [dict(r) for r in s[GP].to_dict("records")]


def refit(df, cols, h, Y, grid, ticker, only_final=None):
    """Полная ячейка. only_final=(point, n) — пропустить настройку (для теста «будущее не влияет» на итоговую модель)."""
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()].reset_index(drop=True)
    rv = d[f"y{h}"].to_numpy(float)
    y = np.log(rv + EPS)
    tr, va, fi, te = windows(d, h, Y)
    curve, vh = [], {}
    if only_final is None:
        dtr, dva = dm(d[tr], cols, y[tr]), dm(d[va], cols)
        for i, p in enumerate(grid):
            b = fit(p, dtr, max(NS))
            for n in NS:
                yh = b.predict(dva, iteration_range=(0, n))
                vh[(i, n)] = yh
                curve.append((i, n, qlike(rv[va], yh)))
        bi, bn, bq = min(curve, key=lambda r: (r[2], r[0], r[1]))
    else:
        (bi, bn), bq = only_final, float("nan")
    bf = fit(grid[bi], dm(d[fi], cols, y[fi]), bn)
    yfin = bf.predict(dm(d[fi], cols))
    s2v = var1(rv[va], y[va], vh[(bi, bn)]) if vh else float("nan")
    return dict(point=bi, n=bn, q=bq, curve=curve, s2_tr=var1(rv[fi], y[fi], yfin), s2_val=s2v,
                n_tr=int(tr.sum()), n_va=int(va.sum()), n_fin=int(fi.sum()), n_te=int(te.sum()),
                dates=d.loc[te, "date"].to_numpy(), yhat=bf.predict(dm(d[te], cols)), masks=(tr, va, fi, te), d=d)
