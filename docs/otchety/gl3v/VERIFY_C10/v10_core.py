"""VERIFY_C10: ядро проверки цикла C10 (свой код; пакеты models_v2/gl3v/t4c10, t4c7, t4c9, common, stat не импортируются).

Спецификация — карточки `T4/C10/C10_CARD_h{1,5,22}.md`, `ARH10.md` разд. 1, 3, 7 и докстринги модулей автора (читались как текст).
Из VERIFY_C8/VERIFY_C9 (код предыдущих независимых проверяющих) берутся только: DM-HLN, Холм, бутстрап, чтение точных версий FIX, блочная перестановка к2.
Данные >= 2026-03-02 не читаются: панель, склад M10, ряды KAL режутся date <= 2025-12-31 при чтении.
QLIKE = y/f - ln(y/f) - 1; М17 = среднее по бумагам среднего QLIKE бумаги.
"""
import hashlib
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "VERIFY_C9"))
import v9_core as C9  # noqa: E402  (код проверяющего C9; тянет C8)

C8 = C9.C8
R, G, T4, OT, FIX = C9.R, C9.G, C9.T4, C9.OT, C9.FIX
DEV_END = pd.Timestamp("2021-12-31")
END = pd.Timestamp("2025-12-31")
FEAT = R / "moex_volatility/data/features/features_all.parquet"
TICKERS = C8.TK

CLIP, ZCLIP = 1.5, 4.0
LAMS = (10.0, 1.0, 1e-1, 1e-2, 1e-3)
TREES = (50, 100, 200, 400)
NTHREADS = int(os.environ.get("V10_THREADS", "2"))
GBM_P = dict(objective="gamma", learning_rate=0.03, num_leaves=7, min_data_in_leaf=400, feature_fraction=0.8, lambda_l2=10.0,
             num_threads=NTHREADS, deterministic=True, force_row_wise=True, verbose=-1, seed=42)

G4 = ["r1", "r5", "r22", "rn1", "rn5", "rn22"]
G5 = ["vol22", "vol250"]
G2 = ["neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]
G11 = ["e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"]
ELL = ["ellL", "ellX"]
NEW = G4 + G5 + G2 + G11
INT_COLS = ELL + NEW
HG_COLS = NEW[:13]
SHIFT = 252

sha_file, bits, arr_sha, codes = C9.sha_file, C9.bits, C9.arr_sha, C9.codes
qlike, m17, m17_frame, d1_frame, m17_years, per_ticker, dm = C9.qlike, C9.m17, C9.m17_frame, C9.d1_frame, C9.m17_years, C9.per_ticker, C9.dm
holm, perm_block = C9.holm, C9.perm_block
dt_card = C9.dt_card


# ---------------- входы ----------------
def c8_unit(h):
    """Ключ (date, ticker, y, tp) и ln HH½ (B0) единицы C8 dev."""
    return C9.c8_unit(h)


def c8_full(h):
    return C9.c8_full(h)


def _rd(rel, cols=None, flt=None):
    flt = END if flt is None else flt                    # END можно подменить (тест усечения PIT); по умолчанию 2025-12-31
    d = pd.read_parquet(G / rel, columns=cols, filters=[("date", "<=", flt)])
    d["date"] = pd.to_datetime(d["date"])
    return d


def core_k(scope):
    """Ядро HAR-J FINAL + КЛ1 (KAL): date, ticker, tp, y, lk = ln f_s0."""
    d = _rd(f"KAL/KAL.HARJ.KL1.{scope}.h1.parquet", ["date", "ticker", "rv", "tp", "f_s0"])
    d["tp"] = pd.to_datetime(d["tp"])
    d["lk"] = np.log(d["f_s0"].to_numpy(float))
    return d.rename(columns={"rv": "y"})[["date", "ticker", "tp", "y", "lk"]]


def channels(scope):
    """ln каналов ℓ: X = KAL.XGB.KL2 (среднее ln f_s* по зёрнам), L = T3c5.F2f (КЛ0, одно зерно); окно date <= граница scope."""
    lim = DEV_END if scope == "dev" else END
    x = _rd(f"KAL/KAL.XGB.KL2.{scope}.h1.parquet", flt=lim)
    sc = sorted(c for c in x.columns if c.startswith("f_s") and c[3:].isdigit())
    x["lx"] = np.log(x[sc].to_numpy(float)).mean(axis=1)
    l = _rd("T3/T3c5.F2f.full.h1.s0.parquet", ["date", "ticker", "f"], lim)
    l["ll"] = np.log(l["f"].to_numpy(float))
    m = x[["date", "ticker", "lx"]].merge(l[["date", "ticker", "ll"]], on=["date", "ticker"], how="inner", validate="one_to_one")
    return m


def m10_table():
    t = _rd("T4/C1_m10_tables.full.parquet").drop(columns="xWs")
    w = _rd("T4/C1_m10_tables.r2.parquet", ["date", "ticker", "xWs"])
    return t.merge(w, on=["date", "ticker"], how="left", validate="one_to_one")[["date", "ticker", "e", "z2", "z3", "xD", "xWs", "lg"]]


def panel_features():
    """Признаки NEW по строкам панели (date, ticker) — только прошлое и день d."""
    cols = ["date", "ticker", "rv", "rsv_neg", "rv_morning", "rv_evening", "bv", "rskew", "close", "volume"]
    p = pd.read_parquet(FEAT, columns=cols, filters=[("date", "<=", END)])
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    rv = p["rv"].clip(lower=1e-12)
    f = pd.DataFrame({"date": p["date"], "ticker": p["ticker"]})
    f["neg_sh"] = p["rsv_neg"] / rv
    f["morn_sh"] = p["rv_morning"] / rv
    f["even_sh"] = p["rv_evening"] / rv
    f["bv_rv"] = np.log((p["bv"] / rv).clip(lower=1e-6))
    f["rskew"] = p["rskew"]
    lc = np.log(p["close"].clip(lower=1e-12))
    for n in (1, 5, 22):
        r = lc - g["close"].transform(lambda s, n=n: np.log(s.clip(lower=1e-12)).shift(n))
        f[f"r{n}"], f[f"rn{n}"] = r, np.minimum(r, 0)
    lv = np.log(p["volume"].clip(lower=1))
    f["vol22"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(22, min_periods=10).mean())
    f["vol250"] = lv - g["volume"].transform(lambda s: np.log(s.clip(lower=1)).rolling(250, min_periods=60).mean())
    f = f.merge(m10_table(), on=["date", "ticker"], how="left").sort_values(["ticker", "date"]).reset_index(drop=True)
    gg = f.groupby("ticker", sort=False)
    f["e5"] = gg["e"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    f["e22"] = gg["e"].transform(lambda s: s.rolling(22, min_periods=10).mean())
    return f[["date", "ticker"] + NEW]


_FEAT = {}


def frame(scope):
    """Кадр h1: key (date, ticker, y, tp), tk (коды бумаг), d, tp, y, b0 (ln HH½), lk (ядро), X (n × 23, порядок INT_COLS)."""
    if scope == "dev":
        key, b0, _ = c8_unit(1)
        key = key.copy()
    else:
        d = c8_full(1)
        key = d[["date", "ticker", "y", "tp"]].reset_index(drop=True)
        b0 = d["lnf"].to_numpy(float)
    k = core_k(scope)
    m = key[["date", "ticker"]].merge(k, on=["date", "ticker"], how="left", validate="one_to_one")
    assert not m["lk"].isna().any(), "ядро не покрывает ключ"
    assert np.allclose(m["y"], key["y"], rtol=1e-9, atol=0) and (m["tp"].to_numpy() == key["tp"].to_numpy()).all(), "ядро: факт или t+ не совпали с ключом"
    ch = channels(scope)
    mc = key[["date", "ticker"]].merge(ch, on=["date", "ticker"], how="left", validate="one_to_one")
    assert not mc["lx"].isna().any() and not mc["ll"].isna().any(), "каналы не покрывают ключ"
    if "f" not in _FEAT:
        _FEAT["f"] = panel_features()
    f = key[["date", "ticker"]].merge(_FEAT["f"], on=["date", "ticker"], how="left", validate="one_to_one")
    lk = m["lk"].to_numpy(float)
    f["ellL"], f["ellX"] = mc["ll"].to_numpy(float) - lk, mc["lx"].to_numpy(float) - lk
    X = f[INT_COLS].to_numpy(float)
    assert key["date"].max() <= (DEV_END if scope == "dev" else END)
    return dict(scope=scope, key=key, tk=codes(key["ticker"]), d=key["date"].to_numpy("datetime64[ns]"), tp=key["tp"].to_numpy("datetime64[ns]"),
                y=key["y"].to_numpy(float), b0=np.asarray(b0, float), lk=lk, X=X, cols=list(INT_COLS))


# ---------------- формы g ----------------
def weights(tk):
    return 1.0 / np.bincount(tk)[tk]


def std_fit(X, tk):
    st = {}
    for t in np.unique(tk):
        r = tk == t
        mu = np.nanmean(X[r], axis=0)
        sd = np.nanstd(X[r], axis=0, ddof=1) if r.sum() > 1 else np.ones(X.shape[1])
        st[t] = (np.where(np.isfinite(mu), mu, 0.0), np.where(~np.isfinite(sd) | (sd < 1e-12), 1.0, sd))
    return st


def std_apply(X, tk, st):
    Z = np.zeros_like(X)
    for t, (mu, sd) in st.items():
        r = tk == t
        Z[r] = np.clip((X[r] - mu) / sd, -ZCLIP, ZCLIP)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def lin_fit(Z, off, y, w, lam, drop_clip_mask=False):
    from scipy.optimize import minimize
    w = w / np.sum(w)

    def fg(b):
        s = Z @ b
        g = np.clip(s, -CLIP, CLIP)
        e = y * np.exp(-(off + g))
        r = w * (1.0 - e) * (np.abs(s) < CLIP)
        return float(np.sum(w * (e + g))) + lam * float(b @ b), Z.T @ r + 2 * lam * b

    return minimize(fg, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x


def gbm_train(X, y, w, off, n, params=None):
    import lightgbm as lgb
    ds = lgb.Dataset(X, y, weight=w, init_score=off, free_raw_data=False)
    return lgb.train(params or GBM_P, ds, num_boost_round=int(n))


def gbm_g(bst, X, n):
    if n == 0:
        return np.zeros(len(X))
    return np.clip(bst.predict(X, num_iteration=n, raw_score=True), -CLIP, CLIP)


# ---------------- блоки R ----------------
def closed(tp, D):
    """Закрытые пары: t+ строго раньше D; индексы по возрастанию."""
    return np.flatnonzero(tp < D)


def blocks_of(d, tp, P, embargo, n_blocks=3, bmax=84):
    """[(T_b, V_b)]: V_b — три последних блока по L_b = min(84, floor(n_t+/6)) различных дат t+ пула; T_b — пары пула с t+ раньше (первой даты d блока минус embargo сессий календаря)."""
    tpP = tp[P]
    dates = np.unique(tpP)
    lb = min(bmax, len(dates) // 6)
    cal = np.unique(np.concatenate([d[P], tp[P]]))
    out = []
    for b in range(n_blocks):
        g = dates[len(dates) - lb * (n_blocks - b): len(dates) - lb * (n_blocks - b - 1)]
        V = P[(tpP >= g[0]) & (tpP <= g[-1])]
        i = int(np.searchsorted(cal, tp[V].min())) - embargo
        assert i >= 0
        out.append((P[tp[P] < cal[i]], V))
    return out


def m17q(y, lnf, tk):
    q = qlike(y, lnf)
    return float((np.bincount(tk, q) / np.bincount(tk)).mean())


def decide_mean(Gd, keys, min_w=2):
    """≥ min_w блоков с выигрышем (G<0); из допущенных — наименьшее среднее G; ничья — более сильное сжатие (раньше в keys)."""
    w = {k: int(sum(g < 0 for g in Gd[k])) for k in keys}
    ok = [k for k in keys if w[k] >= min_w]
    return (min(ok, key=lambda k: (float(np.mean(Gd[k])), keys.index(k))) if ok else 0.0), w


def decide_mode(Gd, keys, mode, min_w=2):
    """Варианты для чувствительности: 'mean' — как карточка; 'wins' — максимум выигранных блоков, ничья — большее сжатие; 'best' — минимум среднего G без условия 2 из 3."""
    w = {k: int(sum(g < 0 for g in Gd[k])) for k in keys}
    if mode == "mean":
        return decide_mean(Gd, keys, min_w)
    if mode == "wins":
        ok = [k for k in keys if w[k] >= min_w]
        if not ok:
            return 0.0, w
        mx = max(w[k] for k in ok)
        return [k for k in ok if w[k] == mx][0], w
    if mode == "best":
        k = min(keys, key=lambda k: (float(np.mean(Gd[k])), keys.index(k)))
        return (k if float(np.mean(Gd[k])) < 0 else 0.0), w
    raise ValueError(mode)


def walk_g(fr, off, X, kind, years=None, min_dates=200, embargo=1, mode="mean", trees=TREES, lams=LAMS, params=None, fixed=None, record=None):
    """Годовой проход: переоценка 1 января Y по парам с t+ < 1.1.Y; -> ln F (вне включённых лет = off). fixed: {Y: точка} — без выбора (для чувствительности)."""
    d, tp, tk, y = fr["d"], fr["tp"], fr["tk"], fr["y"]
    off = np.asarray(off, float)
    eta = off.copy()
    cand = lams if kind == "lin" else trees
    keys = lams if kind == "lin" else tuple(1.0 / n for n in trees)
    years = range(2017, int(pd.Timestamp(d.max()).year) + 1) if years is None else years
    snaps = []
    for Y in years:
        D0 = np.datetime64(f"{Y}-01-01")
        P = closed(tp, D0)
        nd = len(np.unique(d[P]))
        snap = dict(year=int(Y), active=False, point=0.0, won=0, n_dates=nd, n_pairs=len(P), G={k: [] for k in keys})
        snaps.append(snap)
        if nd < min_dates:
            continue
        snap["active"] = True
        if fixed is not None:
            n = fixed.get(Y, 0)
            if not n:
                continue
        else:
            for T, V in blocks_of(d, tp, P, embargo):
                base = m17q(y[V], off[V], tk[V])
                if kind == "lin":
                    Z = std_apply(X, tk, std_fit(X[T], tk[T]))
                    w = weights(tk[T])
                    outs = {lam: off + np.clip(Z @ lin_fit(Z[T], off[T], y[T], w, lam), -CLIP, CLIP) for lam in cand}
                else:
                    bst = gbm_train(X[T], y[T], weights(tk[T]), off[T], max(cand), params)
                    outs = {n_: off + gbm_g(bst, X, n_) for n_ in cand}
                for k, c in zip(keys, cand):
                    snap["G"][k].append(m17q(y[V], outs[c][V], tk[V]) - base)
            key, w_ = decide_mode(snap["G"], keys, mode)
            snap["won"] = int(w_[key]) if key else 0
            if not key:
                continue
            n = cand[keys.index(key)]
        snap["point"] = float(n)
        te = (d >= D0) & (d < np.datetime64(f"{Y + 1}-01-01"))
        if kind == "lin":
            Z = std_apply(X, tk, std_fit(X[P], tk[P]))
            eta[te] = (off + np.clip(Z @ lin_fit(Z[P], off[P], y[P], weights(tk[P]), n), -CLIP, CLIP))[te]
        else:
            bst = gbm_train(X[P], y[P], weights(tk[P]), off[P], n, params)
            eta[te] = (off + gbm_g(bst, X, n))[te]
        snap["Gm"] = {k: (float(np.mean(v)) if v else float("nan")) for k, v in snap["G"].items()}
    if record is not None:
        record.extend(snaps)
    return eta, snaps


def shifted(x, tk, d, k=SHIFT, fill=np.nan):
    x = np.asarray(x, float)
    out = np.array(np.broadcast_to(np.asarray(fill, float), x.shape))
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i], kind="stable")]
        if len(i) > k:
            out[i[k:]] = x[i[:-k]]
    return out


def shift_cols(fr, X, k=SHIFT):
    return np.column_stack([shifted(X[:, j], fr["tk"], fr["d"], k) for j in range(X.shape[1])])


BASIC = {
    "INT": ("k", INT_COLS, "lin", False),
    "INTn": ("k", NEW, "lin", False),
    "INTl": ("k", ELL, "lin", False),
    "INTg": ("k", [c for c in INT_COLS if c not in G4], "lin", False),
    "INTp": ("k", INT_COLS, "lin", True),
    "HG": ("b0", HG_COLS, "gbm", False),
    "HGp": ("b0", HG_COLS, "gbm", True),
}


def h1_series(fr, want, X=None, **kw):
    """-> ({имя: ln F}, {имя: снимки}); want — нужные имена (с зависимостями INT+, F1, F1p, F1l)."""
    X = fr["X"] if X is None else X
    cols = fr["cols"]
    ix = lambda cs: [cols.index(c) for c in cs]  # noqa: E731
    need = set(want)
    for a, deps in (("INT+", ("INT",)), ("F1", ("INT", "HG")), ("F1p", ("INTp", "HGp")), ("F1l", ("INTl",))):
        if a in need:
            need |= set(deps)
    ser, snaps = {"B0": fr["b0"], "K": fr["lk"]}, {}
    Xs = shift_cols(fr, X) if need & {"INTp", "HGp"} else None
    for nm, (o, cs, kind, sh) in BASIC.items():
        if nm in need:
            ser[nm], snaps[nm] = walk_g(fr, fr["lk"] if o == "k" else fr["b0"], (Xs if sh else X)[:, ix(cs)], kind, **kw)
    if "INT+" in need:
        ser["INT+"], snaps["INT+"] = walk_g(fr, ser["INT"], X, "gbm", **kw)
    if "F1" in need:
        ser["F1"] = 0.5 * (ser["INT"] + ser["HG"])
    if "F1p" in need:
        ser["F1p"] = 0.5 * (ser["INTp"] + ser["HGp"])
    if "F1l" in need:
        ser["F1l"] = 0.5 * (ser["INTl"] + fr["b0"])
    return ser, snaps
