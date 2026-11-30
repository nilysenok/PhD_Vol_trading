"""C11-A, диагностика А1 (потолок, dev): гипотезы внутренней архитектуры гибрида h1 против HH½ и HG цикла 10.

Кадр — `e1_resid.frame(1)` цикла 10 (ядро КЛ1, каналы C7, признаки G2/G4/G5/G11; сторож dev в `c10_common`), ряды C8/C10 —
единицы dev (`c9_common.unit`, сторож). Full не читается. Пишет только stdout. Числа — «потолок / просмотр» (71).

Проход (как Е1 цикла 10, с расширениями): вне выборки 2018–2021; точка R выбирается 1 января Y по трём блокам
(`e1_resid.blocks`: L_b = min(84, ⌊n/6⌋), эмбарго h, правило ≥ 2 из 3, наибольший средний выигрыш); 2017 — опора.
Расширения: (м) помесячная переоценка в точке года (пул t⁺ < начала месяца); (S) оператор нормировки W9 по бумаге:
ln A = clip(g; min_T,i, max_T,i) − ln mean_T,i e^g на строках пула подгонки (и в блоках R, и в итоговой подгонке).

Ряды:
- HGd — повтор HG (HH½ + LightGBM gamma, 13 признаков, деревья {50…400});
- HGt — то же, деревья {200, 400, 800, 1600} (точка R на краю сетки в 3 годах из 4 у HG C10);
- HG23 — HH½ + деревья по 23 признакам INT (ℓ + рычаг + объём + состав + M10);
- A1L — HH½ + LIN по 23 признакам (INT с якорем на гибрид: θ = 0 ⇒ HH½ побитно);
- A1LG — A1L + деревья (13) поверх, одна цепочка на конечном F;
- A2 — пул с заменой LIN-половины: ½ ln B0c8 + ½ ln INT*, INT* = INT C10, где INT неактивен или λ = 10 — LIN C7;
- A2G — A2 + деревья (13) под R;
- HGS, A1LGS — с оператором S; HGm, A1LGm — помесячно;
- TRs — доверие к поправке по σ-состоянию (X1): ln F = (1 − π_s)·ln HH½ + π_s·ln HG, π_s PIT помесячно (`c9_common`);
- плацебо: признаки сдвинуты на 252 сессии бумаги без переноса (опора не трогается).
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import c10_common as K  # noqa: E402  (сторож dev: guard)
import e1_resid as E1  # noqa: E402
import lightgbm as lgb  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
YEARS = (2018, 2019, 2020, 2021)
NEW = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew",
       "e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"]
X23 = ["ellL", "ellX"] + NEW
X13 = NEW[:13]
CLIP = E1.CLIP


def s_op(g, tk, T):
    """Оператор S (W9) по бумаге: clip в [min_T, max_T] и сдвиг на −ln mean_T e^g; T — строки подгонки."""
    out = g.copy()
    for t in np.unique(tk):
        r = tk == t
        rt = r & T
        if rt.sum() < 2:
            continue
        lo, hi = g[rt].min(), g[rt].max()
        c = float(np.log(np.mean(np.exp(g[rt]))))
        out[r] = np.clip(g[r], lo, hi) - c
    return out


def fitters(m, y, off, X, kind, S):
    tk = m["ticker"].to_numpy()

    def lin(T, pts):
        st = E1.std_fit(X, tk, T)
        Z = E1.std_apply(X, tk, st)
        out = {}
        for p in pts:
            b = E1.glm_fit(Z[T], off[T], y[T], E1.wts(tk[T]), p)
            g = np.clip(Z @ b, -CLIP, CLIP)
            out[p] = off + (s_op(g, tk, T) if S else g)
        return out

    def gbm(T, pts):
        ds = lgb.Dataset(X[T], y[T], weight=E1.wts(tk[T]), init_score=off[T], free_raw_data=False)
        bst = lgb.train(E1.GBM_P, ds, num_boost_round=max(pts))
        out = {}
        for p in pts:
            g = np.clip(bst.predict(X, num_iteration=p, raw_score=True), -CLIP, CLIP)
            out[p] = off + (s_op(g, tk, T) if S else g)
        return out
    return lin if kind == "lin" else gbm


def walk(m, y, off, X, kind, cands, monthly=False, S=False):
    tp, dt = m["tp"].to_numpy(), m["date"].to_numpy()
    tk = m["ticker"].to_numpy()
    eta, pts = off.copy(), {}
    fp = fitters(m, y, off, X, kind, S)
    order = list(cands)  # от сильного сжатия к слабому
    for Y in YEARS:
        pool = tp < np.datetime64(f"{Y}-01-01")
        bl = E1.blocks(m, pool, 1)
        if bl is None:
            pts[Y] = "0"
            continue
        gains = {c: [] for c in cands}
        for T, V in bl:
            base = E1.m17m(m, y, off, V)
            out = fp(T, cands)
            for c in cands:
                gains[c].append(base - E1.m17m(m, y, out[c], V))
        ok = [c for c in cands if sum(g > 0 for g in gains[c]) >= 2]
        if not ok:
            pts[Y] = "0"
            continue
        best = max(ok, key=lambda c: (np.mean(gains[c]), -order.index(c)))
        pts[Y] = f"{best:g}"
        te = (dt >= np.datetime64(f"{Y}-01-01")) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        if not monthly:
            eta[te] = fp(pool, (best,))[best][te]
            continue
        per = pd.to_datetime(m["date"]).dt.to_period("M").to_numpy()
        for P in sorted(set(per[te])):
            rows = te & (per == P)
            T = tp < np.datetime64(P.start_time)
            eta[rows] = fp(T, (best,))[best][rows]
    _ = tk
    return eta, pts


def placebo(m, X):
    return np.column_stack([K.shift_sessions(m, X[:, j]) for j in range(X.shape[1])])


def units(m):
    sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
    import c9_common as C
    u8, u10 = C.unit("T4C8H1.unit_h1_O.pkl"), C.unit("T4C10H1.unit_h1_O.pkl")
    out = {}
    for u, names in ((u8, ("B0", "HH½")), (u10, ("INT", "HG", "F1", "K"))):
        k = u["key"][["date", "ticker"]].copy()
        k["date"] = pd.to_datetime(k["date"])
        for n in names:
            kk = k.assign(v=C.as_ln(u["series"][n]))
            out[n if u is u10 else ("B0c8" if n == "B0" else n)] = m[["date", "ticker"]].merge(
                kk, on=["date", "ticker"], how="left", validate="one_to_one")["v"].to_numpy()
    out["LIN"] = 2 * out["HH½"] - out["B0c8"]
    sn = u10["snaps"]["INT"]
    weak = [int(r["year"]) for _, r in sn.iterrows() if (not r["active"]) or float(r["point"]) in (0.0, 10.0)]
    yr = m["date"].dt.year.to_numpy()
    ints = out["INT"].copy()
    ints[np.isin(yr, weak)] = out["LIN"][np.isin(yr, weak)]
    out["A2"] = 0.5 * (out["B0c8"] + ints)
    return out


def report(m, y, ser, base_names, mask_all):
    yr = m["date"].dt.year.to_numpy()
    for win, msk in (("dev 2017–2021", mask_all), ("2018–2021", mask_all & (yr >= 2018))):
        km = m[msk].reset_index(drop=True)
        print(f"\n## окно {win}: строк {msk.sum()}\n{K.C.HEAD}")
        for bn in base_names:
            for nm, v in ser.items():
                if nm == bn:
                    continue
                print(K.C.fmt(K.row(km, y[msk], ser[bn][msk], v[msk], 1, nm, bn)))
            print()


def main(parts):
    t0 = time.time()
    m, _, hy = E1.frame(1)
    K.guard(m)
    y = m["y"].to_numpy()
    hh = hy["HH½"]
    U = units(m)
    if np.nanmax(np.abs(U["HH½"] - hh)) > 1e-12:
        raise SystemExit("HH½ кадра ≠ HH½ единицы C8")
    ok = np.isfinite(hh) & np.isfinite(U["HG"]) & np.isfinite(U["A2"])
    tk = m["ticker"].to_numpy()
    m["ellH"] = hh - m["lk"].to_numpy()
    X13a, X23a = m[X13].to_numpy(float), m[X23].to_numpy(float)
    ser = {"HH½": hh, "HG": U["HG"], "F1": U["F1"], "A2": U["A2"]}
    pts = {}
    T_STD, T_EXT = (50, 100, 200, 400), (200, 400, 800, 1600)
    L = E1.GRID
    if "a" in parts:
        ser["HGd"], pts["HGd"] = walk(m, y, hh, X13a, "gbm", T_STD)
        ser["HGt"], pts["HGt"] = walk(m, y, hh, X13a, "gbm", T_EXT)
        ser["HG23"], pts["HG23"] = walk(m, y, hh, X23a, "gbm", T_STD)
        ser["A1L"], pts["A1L"] = walk(m, y, hh, X23a, "lin", L)
        ser["A1LG"], pts["A1LG"] = walk(m, y, ser["A1L"], X13a, "gbm", T_STD)
        ser["A2G"], pts["A2G"] = walk(m, y, U["A2"], X13a, "gbm", T_STD)
        print(f"[a {time.time() - t0:.0f} с] точки R: {pts}")
    if "b" in parts:
        ser["INL"], pts["INL"] = walk(m, y, U["LIN"], X23a, "lin", L)
        ser["A3"] = 0.5 * (U["B0c8"] + ser["INL"])
        ser["A3G"], pts["A3G"] = walk(m, y, ser["A3"], X13a, "gbm", T_STD)
        ser["A3Gt"], pts["A3Gt"] = walk(m, y, ser["A3"], X13a, "gbm", T_EXT)
        ser["A3GtS"], pts["A3GtS"] = walk(m, y, ser["A3"], X13a, "gbm", T_EXT, S=True)
        ser["A2Gt"], pts["A2Gt"] = walk(m, y, U["A2"], X13a, "gbm", T_EXT)
        ser["HGtS"], pts["HGtS"] = walk(m, y, hh, X13a, "gbm", T_EXT, S=True)
        P13, P23 = placebo(m, X13a), placebo(m, X23a)
        ser["INLp"], pts["INLp"] = walk(m, y, U["LIN"], P23, "lin", L)
        ser["A3p"] = 0.5 * (U["B0c8"] + ser["INLp"])
        ser["A3Gtp"], pts["A3Gtp"] = walk(m, y, ser["A3p"], P13, "gbm", T_EXT)
        ser["HGtp"], pts["HGtp"] = walk(m, y, hh, P13, "gbm", T_EXT)
        print(f"[b {time.time() - t0:.0f} с] точки R: {pts}")
    if "c" in parts:
        ser["HGtmS"], pts["HGtmS"] = walk(m, y, hh, X13a, "gbm", T_EXT, monthly=True, S=True)
        ser["HGtS"], pts["HGtS"] = walk(m, y, hh, X13a, "gbm", T_EXT, S=True)
        ser["HGtm"], pts["HGtm"] = walk(m, y, hh, X13a, "gbm", T_EXT, monthly=True)
        ser["INL"], pts["INL"] = walk(m, y, U["LIN"], X23a, "lin", L)
        ser["A3"] = 0.5 * (U["B0c8"] + ser["INL"])
        ser["A3GtmS"], pts["A3GtmS"] = walk(m, y, ser["A3"], X13a, "gbm", T_EXT, monthly=True, S=True)
        P13, P23 = placebo(m, X13a), placebo(m, X23a)
        ser["HGtmSp"], pts["HGtmSp"] = walk(m, y, hh, P13, "gbm", T_EXT, monthly=True, S=True)
        ser["INLp"], pts["INLp"] = walk(m, y, U["LIN"], P23, "lin", L)
        ser["A3p"] = 0.5 * (U["B0c8"] + ser["INLp"])
        ser["A3GtmSp"], pts["A3GtmSp"] = walk(m, y, ser["A3p"], P13, "gbm", T_EXT, monthly=True, S=True)
        print(f"[c {time.time() - t0:.0f} с] точки R: {pts}")
    if "s" in parts:
        ser["HGS"], pts["HGS"] = walk(m, y, hh, X13a, "gbm", T_STD, S=True)
        if "A1L" not in ser:
            ser["A1L"], pts["A1L"] = walk(m, y, hh, X23a, "lin", L)
        ser["A1LS"], pts["A1LS"] = walk(m, y, hh, X23a, "lin", L, S=True)
        ser["A1LGS"], pts["A1LGS"] = walk(m, y, ser["A1LS"], X13a, "gbm", T_STD, S=True)
        print(f"[s {time.time() - t0:.0f} с] точки R: {pts}")
    if "m" in parts:
        ser["HGm"], pts["HGm"] = walk(m, y, hh, X13a, "gbm", T_STD, monthly=True)
        ser["HGtm"], pts["HGtm"] = walk(m, y, hh, X13a, "gbm", T_EXT, monthly=True)
        ser["HGt"], pts["HGt"] = walk(m, y, hh, X13a, "gbm", T_EXT)
        print(f"[m {time.time() - t0:.0f} с] точки R: {pts}")
    if "p" in parts:
        P13, P23 = placebo(m, X13a), placebo(m, X23a)
        if "A1L" not in ser:
            ser["A1L"], pts["A1L"] = walk(m, y, hh, X23a, "lin", L)
        ser["A1Lp"], pts["A1Lp"] = walk(m, y, hh, P23, "lin", L)
        ser["A1LGp"], pts["A1LGp"] = walk(m, y, ser["A1Lp"], P13, "gbm", T_STD)
        ser["A2Gp"], pts["A2Gp"] = walk(m, y, U["A2"], P13, "gbm", T_STD)
        print(f"[p {time.time() - t0:.0f} с] точки R: {pts}")
    if "t" in parts:
        st, _ = K.C.pit_state_sigma(m[["date", "ticker", "tp", "y"]], y, 1)
        kk = m[ok].reset_index(drop=True)
        w_all, _ = K.C.pit_weight(kk, y[ok], hh[ok], U["HG"][ok])
        w_st = K.C.pit_weight_state(kk, y[ok], hh[ok], U["HG"][ok], st[ok])
        for nm, w in (("TRa", w_all), ("TRs", w_st)):
            v = np.full(len(y), np.nan)
            v[ok] = (1 - w) * hh[ok] + w * U["HG"][ok]
            ser[nm] = v
        yrs = kk["date"].dt.year.to_numpy()
        print("π по σ-состоянию (среднее за год, низк/сред/выс):",
              {int(Yr): [round(float(w_st[(yrs == Yr) & (st[ok] == s_)].mean()), 2) for s_ in (0, 1, 2)] for Yr in np.unique(yrs)})
    ok = ok & np.all(np.isfinite(np.column_stack(list(ser.values()))), axis=1)
    _ = tk
    report(m, y, ser, ("HH½", "HG"), ok)
    print(f"[всего {time.time() - t0:.0f} с]")
    print("OK a1")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "asmpt"))
