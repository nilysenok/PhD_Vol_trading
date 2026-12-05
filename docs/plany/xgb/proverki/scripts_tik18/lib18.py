"""Независимый код проверки VERIFY_TIK_T18: ячейки T12_18gp12 (опора 1, ln d0, ln w0, ln m0, sn0, v0 + пол 1-го процентиля + границы v0; деревья на 12 отобранных + w0, m0).
Не импортирует xgbtik. Общие части (панель из снимка, компоненты d0/w0/m0/sn0/v0, окна, шум) — из scripts_tik17/lib17.py (проверен в VERIFY_TIK_T17), здесь добавлено:
пол, границы v0, отбор признаков по total_gain моделей T6_5a якоря Y−1 (модели переобучаются здесь же), ячейка T12_18gp12 / T12_18g12. МНК — нормальные уравнения."""
import sys
import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
sys.path.insert(0, str(R / "docs/plany/xgb/proverki/scripts_tik17"))
from lib17 import *  # noqa: E402,F401,F403  (R, MAT, CELLS, DOC, OWN23, EPS, FIXED, GP, TK, RANGES, NS, TGT_*, panel, windows, prep, stored, poison_fn, qlike, var1, setka, j1, dmat)
from loss17 import load, losses, wins, num  # noqa: E402,F401

K_SEL = 12
FIRST = 2017
TREE_EXTRA = ["w0", "m0"]
GAINS = R / "data/regen/gl3v/XGBTIK/gains"


def floor_of(d):
    """1-й процентиль конечных d0 (= rv дня t) строк d (обучающих строк модели)."""
    x = d["d0"].to_numpy(float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, 0.01)) if len(x) else 0.0


def bounds_of(d):
    v = d["v0"].to_numpy(float)
    v = v[np.isfinite(v)]
    return (float(v.min()), float(v.max())) if len(v) else (-np.inf, np.inf)


def _x(d, floor):
    x = d[["d0", "w0", "m0"]].to_numpy(float)
    return x if floor is None else np.where(np.isfinite(x), np.maximum(x, floor), x)


def usable18(d, floor):
    x = _x(d, floor)
    return np.isfinite(x).all(1) & (x > 0).all(1) & np.isfinite(d["sn0"].to_numpy(float))


def design18(d, floor, bounds=None):
    x, ok = _x(d, floor), usable18(d, floor)
    v0 = d["v0"].to_numpy(float)
    if bounds is not None:
        v0 = np.clip(v0, bounds[0], bounds[1])
    ln = np.log(np.where(ok[:, None], x, 1.0))
    return np.column_stack([np.ones(len(d)), ln[:, 0], ln[:, 1], ln[:, 2], np.where(ok, d["sn0"].to_numpy(float), 0.0), np.where(ok, v0, 0.0)]), ok


def fit18(d, y, mask, floor):
    """МНК (нормальные уравнения) по пригодным строкам маски; цель оценки при floor — max(ln(rv+EPS), ln(floor+EPS)); (коэф | None, n строк)."""
    dm = d[mask]
    X, ok = design18(dm, floor)
    if ok.sum() < MIN_ROWS:
        return None, int(ok.sum())
    yt = np.asarray(y)[mask]
    if floor is not None:
        yt = np.maximum(yt, np.log(floor + EPS))
    X, yt = X[ok], yt[ok]
    return np.linalg.solve(X.T @ X, X.T @ yt), int(ok.sum())


def pred18(d, coef, fb, floor, bounds):
    X, ok = design18(d, floor, bounds)
    out = np.full(len(d), float(fb))
    if coef is not None:
        out[ok] = X[ok] @ coef
    return out


def select12(gains, cols=None, k=K_SEL):
    """gains: {бумага: {признак: total_gain}}; k признаков с наибольшим средним по бумагам, ничья — раньше в cols; результат — в порядке cols."""
    cols = cols or OWN23
    mean = {c: float(np.mean([g.get(c, 0.0) for g in gains.values()])) for c in cols}
    top = set(sorted(cols, key=lambda c: (-mean[c], cols.index(c)))[:k])
    return [c for c in cols if c in top], mean


def saved_gains(h, Ya):
    return {t: json.loads((GAINS / f"{t}_h{h}_{Ya}.json").read_text())["gain"] for t in TK}


def gain_model(df, t, h, Ya, grid):
    """Моя переобученная итоговая модель T6_5a якоря Ya (бумага t, горизонт h): 23 собственных, точка и n из json ячейки T6_5a, обучение — final_train якоря Ya (t⁺ < 1 января Ya),
    base_score не задаётся (как у T6_5a). Возвращает (gain по 23, макс t⁺ обучения, число строк, max|dŷ| против сохранённого прогноза T6_5a года Ya)."""
    q, js = stored("T6_5a", t, h, Ya)
    assert js["params"] == grid[js["point"]]
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Ya)
    X = lambda m: d.loc[m, OWN23].to_numpy(np.float32)
    p = grid[js["point"]]
    mdl = xgb.train({**FIXED, **p, "max_depth": int(p["max_depth"]), "nthread": 1}, xgb.DMatrix(X(fin), label=y[fin], missing=np.nan), num_boost_round=int(js["n_estimators"]))
    pr = mdl.predict(xgb.DMatrix(X(te), missing=np.nan), iteration_range=(0, int(js["n_estimators"])))
    raw = mdl.get_score(importance_type="total_gain")
    return ({c: float(raw.get(f"f{i}", 0.0)) for i, c in enumerate(OWN23)}, d.loc[fin, f"tp{h}"].max(), int(fin.sum()),
            float(np.abs(pr - q["yhat"].to_numpy(float)).max()))


def tree_cols(sel):
    return list(sel) + TREE_EXTRA


def refit18(df, t, h, Y, grid, pt, n, cols, floor_on=True, clip_on=True):
    """Итоговая ячейка T12_18gp12 моим кодом: опора на fin (пол — по fin, границы v0 — по fin, к строкам прогноза), деревья на cols с base_margin, s²-обуч;
    модель настройки — на tr (пол и границы по tr), s²-вал — на валидации. floor_on=False — T12_18g12 (без пола)."""
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    X = lambda m: d.loc[m, cols].to_numpy(np.float32)
    out = {}
    for nm, m in (("fin", fin), ("tune", tr)):
        fl = floor_of(d[m]) if floor_on else None
        co, nf = fit18(d, y, m, fl)
        bd = bounds_of(d[m]) if clip_on else (-np.inf, np.inf)
        base =pred18(d, co, float(np.mean(y[m])), fl, bd)  # для обучающих строк границы тождественны (min/max их же v0)
        out[nm] = dict(coef=co, n=nf, floor=fl, bounds=bd, base=base, fb=float(np.mean(y[m])))
    bf, bt = out["fin"]["base"], out["tune"]["base"]
    mdl = fit_xgb(grid[pt], dmat(X(fin), y[fin], bf[fin]), n)
    yfin = mdl.predict(dmat(X(fin), bm=bf[fin]))
    yte = mdl.predict(dmat(X(te), bm=bf[te]))
    mv = fit_xgb(grid[pt], dmat(X(tr), y[tr], bt[tr]), n)
    yva = mv.predict(dmat(X(va), bm=bt[va]))
    return dict(d=d, te=te, yhat=yte.astype(float), s2_tr=var1(rv[fin], y[fin], yfin), s2_val=var1(rv[va], y[va], yva), out=out, masks=(tr, va, fin, te), rv=rv, y=y,
                base_te=bf[te], n_clip_te=int(((d.loc[te, "v0"] < out["fin"]["bounds"][0]) | (d.loc[te, "v0"] > out["fin"]["bounds"][1])).sum()),
                n_clip_va=int(((d.loc[va, "v0"] < out["tune"]["bounds"][0]) | (d.loc[va, "v0"] > out["tune"]["bounds"][1])).sum()))
