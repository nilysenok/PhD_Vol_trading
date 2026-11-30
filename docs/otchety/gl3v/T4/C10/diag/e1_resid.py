"""C10, диагностика Е1 (потолок, dev): насколько остаток опоры u = ln(y/F_опоры) предсказуем группами признаков.

Опоры: (К) ядро HAR-J FINAL (как в FIX R8: h1, h5 КЛ1; h22 КЛ0); (Б) текущий гибрид B0 C10 (h1 HH½ C8, h5 F5c C9, h22 HS22 C9).
Схема (до регистрации C10; не выбор):
- вне выборки по годам Y = 2018…2021; пул года — пары с t⁺ < 1.1.Y (закрытые);
- поправка g — QLIKE-регрессия остатка БЕЗ свободного члена (уровень — только у опоры, урок INV_P22 / REK2 3.5):
  η = ln F + clip(xᵀβ, ±1,5), потеря y·e^{−η} + η (гамма-GLM с лог-связью и смещением ln F ≡ QLIKE с точностью до константы);
  веса строк 1/n_бумаги в пуле (М17-свёртка); L2: λ·‖β‖²;
- выбор силы — мини-процедура R (как `common/proc_r.py`): 3 блока по L_b = min(84, ⌊n_дат/6⌋) последних дат пула;
  T_b = пул без V_b и без пар, чей отрезок [d, t⁺] пересекает V_b (эмбарго h); точка допускается, если лучше g ≡ 0
  по М17 V_b в ≥ 2 блоках из 3; среди допущенных — наибольший средний выигрыш; ничья — сильнее сжатие; иначе g ≡ 0;
  итоговая подгонка — на всём пуле; < 200 дат пула → g ≡ 0;
- стандартизация — по бумаге, по строкам обучения; клип ±4; NaN → 0;
- GBM — LightGBM `gamma` (та же QLIKE), init_score = ln F опоры, сетка деревьев {50, 100, 200, 400} против 0 той же R;
- плацебо: все признаки сдвинуты на 252 сессии бумаги без переноса; уровень G0 — только свободный член (справочно).
Вывод: Δ % М17 к опоре (плюс — лучше), SE/MDE/p DM (STAT_CARD, одностор.), лет лучше из 4, R²_u, точки R по годам.
"""
from __future__ import annotations

import sys
import time
import warnings

import c10_common as K
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)
YEARS = (2018, 2019, 2020, 2021)
GRID = (10.0, 1.0, 1e-1, 1e-2, 1e-3)  # от сильного сжатия к слабому; g ≡ 0 — всегда отдельно
TREES = (50, 100, 200, 400)
CLIP = 1.5
GBM_P = dict(objective="gamma", learning_rate=0.03, num_leaves=7, min_data_in_leaf=400, feature_fraction=0.8,
             lambda_l2=10.0, num_threads=2, deterministic=True, force_row_wise=True, verbose=-1, seed=42)


def build_features(h: int, key: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p = K.panel().sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    lr = lambda c: np.log(p[c].clip(lower=1e-12))  # noqa: E731
    f = pd.DataFrame({"date": p["date"], "ticker": p["ticker"]})
    f["q_m"] = lr("rv_q") - lr("rv_m0")
    f["w2_w"] = lr("rv_2w") - lr("rv_w0")
    f["neg_sh"] = p["rsv_neg"] / p["rv"].clip(lower=1e-12)
    f["morn_sh"] = p["rv_morning"] / p["rv"].clip(lower=1e-12)
    f["even_sh"] = p["rv_evening"] / p["rv"].clip(lower=1e-12)
    f["bv_rv"] = np.log((p["bv"] / p["rv"].clip(lower=1e-12)).clip(lower=1e-6))
    f["rskew"] = p["rskew"]
    f["lrq"] = np.log(p["rkurt"].clip(lower=1e-6))
    f["rq_x_d"] = np.sqrt(p["rkurt"].clip(lower=0)) * (lr("rv") - lr("rv_m0"))
    lc = np.log(p["close"].clip(lower=1e-12))
    for n in (1, 5, 22):
        r = lc - g["close"].transform(lambda s, n=n: np.log(s.clip(lower=1e-12)).shift(n))
        f[f"r{n}"], f[f"rn{n}"] = r, np.minimum(r, 0)
    lv = np.log(p["volume"].clip(lower=1))
    f["vol22"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(22, min_periods=10).mean())
    f["vol250"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(250, min_periods=60).mean())
    f["mkt_own"] = np.log(p["rv_IMOEX"].clip(lower=1e-12)) - lr("rv")
    f["mkt_m"] = np.log(p["rv_IMOEX"].clip(lower=1e-12)) - np.log(p["idx_IMOEX_rv_annualized_ma22"].clip(lower=1e-12) / 252.0)
    f["rvi"] = np.log(p["close_RVI"].clip(lower=1e-6))
    f["rvi_d5"] = f["rvi"] - g["close_RVI"].transform(lambda s: np.log(s.clip(lower=1e-6)).shift(5))
    f["rvi_own"] = f["rvi"] - 0.5 * np.log(252 * p["rv_m0"].clip(lower=1e-12))
    f["vix"] = np.log(p["yahoo_vix_lag1"].clip(lower=1e-6))
    for c in ("yahoo_sp500_ret5", "yahoo_brent_ret5", "yahoo_dxy_ret5", "yahoo_eem_ret5", "si_fut_diff1"):
        f[c] = p[c]
    f["cny_rv"] = np.log(p["rv_CNYRUB_TOM"].clip(lower=1e-12))
    for c in ("key_rate_cbr", "key_rate_cbr_diff22", "cpi_ru_diff22", "pmi_ru"):
        f[c] = p[c]
    p["prev"] = g["date"].shift(1)
    f = f.merge(K.m10()[["date", "ticker", "e", "z2", "z3", "xD", "xWs", "lg"]], on=["date", "ticker"], how="left")
    f = f.sort_values(["ticker", "date"]).reset_index(drop=True)
    gg = f.groupby("ticker", sort=False)
    f["e5"] = gg["e"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    f["e22"] = gg["e"].transform(lambda s: s.rolling(22, min_periods=10).mean())
    m = key.merge(f, on=["date", "ticker"], how="left", validate="one_to_one")
    prev = p[["ticker", "date", "prev"]].rename(columns={"date": "tp"})
    m = m.merge(prev, on=["ticker", "tp"], how="left", validate="many_to_one")
    gap = (m["tp"] - m["prev"]).dt.days
    m["gap_long"], m["gap_wkend"] = (gap > 3).astype(float), (gap == 3).astype(float)
    m["dow_tp"] = m["tp"].dt.dayofweek.astype(float)
    groups = {
        "G1 память сверх HAR-J (rv_q, rv_2w)": ["q_m", "w2_w"],
        "G1b наклон опоры (ln F)": ["lk_s"],
        "G2 состав дня (полудисп., доли сессии, BV/RV, skew)": ["neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"],
        "G3 HARQ (шум RV)": ["lrq", "rq_x_d"],
        "G4 рычаг (доходности 1/5/22, отриц. части)": ["r1", "r5", "r22", "rn1", "rn5", "rn22"],
        "G5 ликвидность (объём)": ["vol22", "vol250"],
        "G6 рынок (IMOEX RV, RVI)": ["mkt_own", "mkt_m", "rvi", "rvi_d5", "rvi_own"],
        "G7 глобальные (VIX, S&P, нефть, курс)": ["vix", "yahoo_sp500_ret5", "yahoo_brent_ret5", "yahoo_dxy_ret5", "yahoo_eem_ret5", "si_fut_diff1", "cny_rv"],
        "G8 макро (ставка, CPI, PMI)": ["key_rate_cbr", "key_rate_cbr_diff22", "cpi_ru_diff22", "pmi_ru"],
        "G9 календарь t⁺ (перерыв, день недели)": ["gap_long", "gap_wkend", "dow_tp"],
        "G10 каналы ML (ℓ_L, ℓ_X к ядру)": ["ellL", "ellX"],
        "G11 M10 SBER (DRe e, W9 z2 z3, W1-A xWs, xD)": ["e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"],
        "G12 режим (X1/RG: σ-терциль, × ℓ, × e)": ["s_hi", "s_lo", "s_hi_ell", "s_lo_ell", "s_hi_e"],
        "G13 горизонты (ядра/гибриды других h того же d)": ["hz1", "hz2", "hz3"],
    }
    return m, groups


def std_fit(X, tk, tr):
    st = {}
    for t in np.unique(tk):
        r = tr & (tk == t)
        mu = np.nanmean(X[r], axis=0) if r.any() else np.zeros(X.shape[1])
        sd = np.nanstd(X[r], axis=0, ddof=1) if r.sum() > 1 else np.ones(X.shape[1])
        sd = np.where(~np.isfinite(sd) | (sd < 1e-12), 1.0, sd)
        st[t] = (np.where(np.isfinite(mu), mu, 0.0), sd)
    return st


def std_apply(X, tk, st):
    Z = np.zeros_like(X)
    for t, (mu, sd) in st.items():
        r = tk == t
        Z[r] = np.clip((X[r] - mu) / sd, -4, 4)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def wts(tk):
    s = pd.Series(tk)
    return (1.0 / s.map(s.value_counts())).to_numpy()


def glm_fit(Z, off, y, w, lam):
    w = w / w.sum()

    def fg(b):
        s = Z @ b
        g = np.clip(s, -CLIP, CLIP)
        e = y * np.exp(-(off + g))
        r = w * (1.0 - e) * (np.abs(s) < CLIP)
        return float(np.sum(w * (e + g))) + lam * float(b @ b), Z.T @ r + 2 * lam * b

    return minimize(fg, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x


def m17m(key, y, eta, mask):
    return K.m17(key[mask].reset_index(drop=True), K.qlike(y[mask], eta[mask]))


def blocks(key, pool, h):
    """Три блока V_b (последние 3·L_b дат пула) и T_b (пул без V_b и без пар, пересекающих V_b)."""
    dt, tp = key["date"].to_numpy(), key["tp"].to_numpy()
    ds = np.unique(dt[pool])
    if len(ds) < 200:
        return None
    L = min(84, len(ds) // 6)
    out = []
    for b in range(3):
        seg = ds[len(ds) - (3 - b) * L: len(ds) - (2 - b) * L]
        v = pool & (dt >= seg[0]) & (dt <= seg[-1])
        vend = tp[v].max()
        t = pool & ~v & ((tp < seg[0]) | (dt > vend))
        out.append((t, v))
    return out


def walk(key, y, off, X, h, kind):
    tk, tp, dt = key["ticker"].to_numpy(), key["tp"].to_numpy(), key["date"].to_numpy()
    eta = off.copy()
    pts = {}

    def fit_pred(point, tr):
        if kind == "lin":
            st = std_fit(X, tk, tr)
            Z = std_apply(X, tk, st)
            b = glm_fit(Z[tr], off[tr], y[tr], wts(tk[tr]), point)
            return off + np.clip(Z @ b, -CLIP, CLIP)
        ds = lgb.Dataset(X[tr], y[tr], weight=wts(tk[tr]), init_score=off[tr], free_raw_data=False)
        bst = lgb.train(GBM_P, ds, num_boost_round=point)
        return off + np.clip(bst.predict(X, raw_score=True), -CLIP, CLIP)

    cands = GRID if kind == "lin" else TREES
    for Y in YEARS:
        pool = tp < np.datetime64(f"{Y}-01-01")
        te = (dt >= np.datetime64(f"{Y}-01-01")) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        bl = blocks(key, pool, h)
        if bl is None:
            pts[Y] = "0"
            continue
        gains = {c: [] for c in cands}
        for t, v in bl:
            base = m17m(key, y, off, v)
            if kind == "gbm":
                ds = lgb.Dataset(X[t], y[t], weight=wts(tk[t]), init_score=off[t], free_raw_data=False)
                bst = lgb.train(GBM_P, ds, num_boost_round=max(cands))
                for c in cands:
                    e = off + np.clip(bst.predict(X, num_iteration=c, raw_score=True), -CLIP, CLIP)
                    gains[c].append(base - m17m(key, y, e, v))
            else:
                for c in cands:
                    gains[c].append(base - m17m(key, y, fit_pred(c, t), v))
        ok = [c for c in cands if sum(gv > 0 for gv in gains[c]) >= 2]
        if not ok:
            pts[Y] = "0"
            continue
        best = max(ok, key=lambda c: (np.mean(gains[c]), -cands.index(c)))
        eta[te] = fit_pred(best, pool)[te]
        pts[Y] = f"{best:g}"
    return eta, pts


def level_g0(key, y, off):
    tk, tp, dt = key["ticker"].to_numpy(), key["tp"].to_numpy(), key["date"].to_numpy()
    eta = off.copy()
    for Y in YEARS:
        pool = tp < np.datetime64(f"{Y}-01-01")
        te = (dt >= np.datetime64(f"{Y}-01-01")) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        w = wts(tk[pool])
        eta[te] = off[te] + float(np.log(np.sum(w * y[pool] * np.exp(-off[pool])) / w.sum()))
    return eta


def line(nm, k, key, y, base, alt, oos, h, pts):
    kk = key[oos].reset_index(drop=True)
    lb, la = K.qlike(y[oos], base[oos]), K.qlike(y[oos], alt[oos])
    mb, ma = K.m17(kk, lb), K.m17(kk, la)
    yrs = kk["date"].dt.year.to_numpy()
    bt = sum(K.m17(kk, la, yrs == Y) < K.m17(kk, lb, yrs == Y) - 1e-15 for Y in YEARS)
    r = K.dm(kk, la, lb, h)
    u = np.log(y[oos]) - base[oos]
    r2 = 1 - np.var(u - (alt[oos] - base[oos])) / np.var(u)
    print(f"{nm} | {k} | {ma:.5f} | {100 * (1 - ma / mb):+.2f} | {r['se_pct']} | {r['mde_pct']} | {r['p']} | {bt} | {r2:+.4f} | "
          + ",".join(str(pts[Y]) for Y in YEARS))
    return la


def frame(h):
    key = K.core(h).merge(K.channels(h), on=["date", "ticker"], how="left", validate="one_to_one")
    m, groups = build_features(h, key)
    y, lk = m["y"].to_numpy(), m["lk"].to_numpy()
    m["ellL"], m["ellX"] = m["ll"] - lk, m["lx"] - lk
    st, _ = K.C.pit_state_sigma(m[["date", "ticker", "tp", "y"]], y, h)
    m["s_hi"], m["s_lo"] = (st == 2).astype(float), (st == 0).astype(float)
    m["s_hi_ell"], m["s_lo_ell"], m["s_hi_e"] = m["s_hi"] * m["ellL"], m["s_lo"] * m["ellL"], m["s_hi"] * m["e"]
    if h == 1:
        o5 = K.core(5)[["date", "ticker", "lk"]].rename(columns={"lk": "o5"})
        m = m.merge(o5, on=["date", "ticker"], how="left", validate="one_to_one")
        m["hz1"], m["hz2"], m["hz3"] = m["o5"] - lk, np.nan, np.nan
    elif h == 5:
        m["hz1"], m["hz2"], m["hz3"] = K.other_h(1, m, "core") - lk, K.other_h(1, m, "hyb") - lk, np.nan
    else:
        m["hz1"], m["hz2"], m["hz3"] = K.other_h(1, m, "core") - lk, K.other_h(5, m, "core") - lk, K.other_h(5, m, "hyb") - lk
    hy = K.hybrids(h, m)
    return m, groups, hy


def main(hs=(1, 5, 22)):
    t0 = time.time()
    for h in hs:
        m, groups, hy = frame(h)
        y, lk = m["y"].to_numpy(), m["lk"].to_numpy()
        b0name = {1: "HH½", 5: "F5c", 22: "HS22"}[h]
        oos = m["date"].dt.year.isin(YEARS).to_numpy() & np.isfinite(hy[b0name])
        kk = m[oos].reset_index(drop=True)
        print(f"\n## h = {h}: строк {len(m)}, вне выборки 2018–2021 {oos.sum()}")
        print(f"М17 те же строки: ядро {K.m17(kk, K.qlike(y[oos], lk[oos])):.5f}; "
              + "; ".join(f"{n} {K.m17(kk, K.qlike(y[oos], v[oos])):.5f}" for n, v in hy.items()))
        for oname, off in (("К (ядро HAR-J)", lk), (f"Б (гибрид {b0name})", hy[b0name])):
            m["lk_s"] = off
            print(f"\n### опора {oname}\nгруппа | признаков | М17 | Δ % к опоре | SE % | MDE % | p DM | лет лучше из 4 | R²_u | точка R по годам")
            line("G0 уровень (свободный член, справочно)", 1, m, y, off, level_g0(m, y, off), oos, h, {Y: "—" for Y in YEARS})
            allc = []
            for gname, cols in groups.items():
                cols = [c for c in cols if c in m and m[c].notna().any()]
                allc += cols
                eta, pts = walk(m, y, off, m[cols].to_numpy(float), h, "lin")
                line(gname, len(cols), m, y, off, eta, oos, h, pts)
            allc = list(dict.fromkeys(allc))
            X = m[allc].to_numpy(float)
            Xp = np.column_stack([K.shift_sessions(m, X[:, j]) for j in range(X.shape[1])])
            for nm, XX, kind in (("ВСЕ, LIN", X, "lin"), ("ВСЕ, LIN, плацебо 252", Xp, "lin"),
                                 ("ВСЕ, GBM", X, "gbm"), ("ВСЕ, GBM, плацебо 252", Xp, "gbm")):
                eta, pts = walk(m, y, off, XX, h, kind)
                line(nm, XX.shape[1], m, y, off, eta, oos, h, pts)
            print(f"[{time.time() - t0:.0f} с]")
    print("OK e1")


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or (1, 5, 22)))
