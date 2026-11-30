"""VUPR (Р8b-VUPR): независимая реализация проверяющего. НЕ импортирует `models_v2.gl3v.upr8`.
Из проекта берутся только общие загрузчики данных/целей и спецификации баз: `common.data`, `t2.ctx`/`t2.steps`/`t2.spec` (HP баз XGBoost),
`t3.eng`/`t3s4.fit`/`t3s2.spec` (матрица и HP LightGBM), `t1s3.s3_calc`/`t1c10.c10_feat` (панель и признаки HAR-J). Обучение, отбор входов, КЛ1, М17, (42), устойчивость — свои.
Данные: ctx бустингов — scope dev (даты ≤ 2021-12-31); LightGBM `eng.matrix(..., "full")` — как у автора (строки прогноза берутся только 2017–2021, обучение — t⁺ ≤ конца года якоря − 1).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v"
R = ROOT + "/data/regen/gl3v"
DEV_YEARS = (2017, 2018, 2019, 2020, 2021)
DEV_END = np.datetime64("2021-12-31")
SEEDS = (42, 43, 44)
EPS = 1e-10


def end_of(y: int) -> np.datetime64:
    return np.datetime64(f"{int(y)}-12-31")


# ------------------------------------------------------------------------------------------ ключи окна dev и tp
_KEYS: dict = {}


def dev_keys(h: int) -> pd.DataFrame:
    """Строгое окно dev горизонта h: (date, ticker, tp, y) с y > 0, годом даты ≥ 2017, t⁺ ≤ 31.12.2021 (панель dev)."""
    if h not in _KEYS:
        from models_v2.gl3v.common import data
        p = data.pairs(data.load("dev"), h)
        p = p[(p["y"] > 0) & (p["date"].dt.year >= 2017) & (p["tp"] <= pd.Timestamp("2021-12-31"))]
        _KEYS[h] = p[["date", "ticker", "tp", "y"]].reset_index(drop=True)
    return _KEYS[h]


# ------------------------------------------------------------------------------------------ потеря, КЛ1, М17
def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def kl1_factor(fr: pd.DataFrame, min_pairs: int = 60) -> np.ndarray:
    """КЛ1 по закрытым парам (t⁺ ≤ d) пула кадра: c = exp(Var(e)/2), e = ln(rv/f), Var — несмещённая (n − 1), n < 60 → 1."""
    ok = (fr["rv"].to_numpy(float) > 0) & (fr["f"].to_numpy(float) > 0)
    tp = fr["tp"].to_numpy("datetime64[ns]")[ok]
    e = np.log(fr["rv"].to_numpy(float)[ok] / fr["f"].to_numpy(float)[ok])
    o = np.argsort(tp, kind="stable")
    c1 = np.concatenate([[0.0], np.cumsum(e[o])])
    c2 = np.concatenate([[0.0], np.cumsum(e[o] ** 2)])
    n = np.searchsorted(tp[o], fr["date"].to_numpy("datetime64[ns]"), side="right")
    nn = np.maximum(n, 2).astype(float)
    var = np.maximum((c2[n] - c1[n] ** 2 / nn) / (nn - 1.0), 0.0)
    return np.where(n >= min_pairs, np.exp(var / 2.0), 1.0)


def with_tp(fr: pd.DataFrame, h: int) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f) + tp из панели; в окно dev попадают только строки строгих ключей."""
    k = dev_keys(h)[["date", "ticker", "tp"]]
    m = fr[["date", "ticker", "rv", "f"]].merge(k, on=["date", "ticker"], how="inner")
    return m.sort_values(["date", "ticker"]).reset_index(drop=True)


def loss_series(frames: list, h: int, kl: str) -> pd.DataFrame:
    """Потеря строки: среднее по зёрнам потерь кадров (каждый кадр калибруется отдельно). Столбцы date, ticker, rv, year, loss."""
    outs = []
    for fr in frames:
        d = with_tp(fr, h)
        if kl == "KL1":
            d["f"] = d["f"].to_numpy(float) * kl1_factor(d)
        elif kl != "KL0":
            raise ValueError(kl)
        d["loss"] = qlike(d["rv"], d["f"])
        outs.append(d.set_index(["date", "ticker"])[["rv", "loss"]])
    base = outs[0].copy()
    for o in outs[1:]:
        assert base.index.equals(o.index), "кадры зёрен на разных ключах"
    base["loss"] = np.mean([o["loss"].to_numpy() for o in outs], axis=0)
    base = base.reset_index()
    base["year"] = base["date"].dt.year
    return base


def pair(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    L = a.merge(b[["date", "ticker", "loss"]], on=["date", "ticker"], suffixes=("_a", "_b"))
    L = L.rename(columns={"loss_a": "a", "loss_b": "b"})
    return L[["date", "ticker", "rv", "year", "a", "b"]].sort_values(["date", "ticker"]).reset_index(drop=True)


def m17(L: pd.DataFrame, col: str, years=DEV_YEARS) -> float:
    s = L[L["year"].isin(years)].groupby("ticker")[col].mean()
    assert len(s) == 17
    return float(s.mean())


def pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def stability(L: pd.DataFrame) -> dict:
    tk = L.groupby("ticker")[["a", "b"]].mean()
    t = {k: pct(r["a"], r["b"]) for k, r in tk.iterrows()}
    ys = {}
    for y in DEV_YEARS:
        s = L[L["year"] == y].groupby("ticker")[["a", "b"]].mean()
        ys[y] = pct(s["a"].mean(), s["b"].mean())
    w = L[(L["date"] >= "2020-02-01") & (L["date"] <= "2020-04-30")].groupby("ticker")[["a", "b"]].mean()
    return {"tickers_ok": int(sum(v <= 1.0 for v in t.values())), "years_ok": int(sum(v <= 1.0 for v in ys.values())), "t": t, "y": ys,
            "crisis2020": pct(w["a"].mean(), w["b"].mean()), "n_t": len(t)}


# ------------------------------------------------------------------------------------------ бутстрап (42): стационарный по датам, циркулярный
def boot_upper(L: pd.DataFrame, h: int, B: int = 2000, seed: int = 2811, chunk: int = 500) -> dict:
    """Свой код по описанию `stat/boot.py` (шапка): единица — дата; средняя длина блока max(22, 2h); Λ* = 100(М17*_a / М17*_b − 1); 90-й процентиль."""
    dates = np.sort(L["date"].unique())
    tk = np.sort(L["ticker"].unique())
    r = np.searchsorted(dates, L["date"].to_numpy())
    c = np.searchsorted(tk, L["ticker"].to_numpy())
    A, Bm, P = (np.zeros((len(dates), len(tk))) for _ in range(3))
    A[r, c], Bm[r, c], P[r, c] = L["a"].to_numpy(float), L["b"].to_numpy(float), 1.0
    T, blk, rng = len(dates), max(22, 2 * h), np.random.default_rng(seed)
    pos = np.arange(T)
    lam = []
    for s in range(0, B, chunk):
        cc = min(chunk, B - s)
        new = rng.random((cc, T)) < 1.0 / blk
        new[:, 0] = True
        start = rng.integers(0, T, size=(cc, T))
        last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        idx = (np.take_along_axis(start, last, axis=1) + (pos - last)) % T
        W = np.stack([np.bincount(row, minlength=T) for row in idx]).astype(float)
        cnt = W @ P
        with np.errstate(invalid="ignore", divide="ignore"):
            lam.append(100.0 * (((W @ A) / cnt).mean(axis=1) / ((W @ Bm) / cnt).mean(axis=1) - 1.0))
    lam = np.concatenate(lam)
    ok = np.isfinite(lam)
    return {"p90": float(np.percentile(lam[ok], 90)), "n_invalid": int((~ok).sum()), "seed": seed, "B": B}


def decide(L: pd.DataFrame, h: int, B: int = 2000, seed: int = 2811) -> dict:
    ma, mb = m17(L, "a"), m17(L, "b")
    loss = pct(ma, mb)
    bt = boot_upper(L, h, B, seed)
    return {"m17_a": ma, "m17_b": mb, "loss": loss, "p90": bt["p90"], "ok42": bool(loss <= 0.5 and bt["p90"] <= 1.0), "n_rows": len(L)}


# ------------------------------------------------------------------------------------------ XGBoost: свой цикл якорей
def xgb_make(hp: dict, seed: int, n: int, es: bool):
    import xgboost as xgb
    kw = {"tree_method": "hist", "max_bin": 256, "n_jobs": 1, "verbosity": 0, **hp, "random_state": int(seed), "n_estimators": int(n)}
    if es:
        kw["early_stopping_rounds"] = 50
    return xgb.XGBRegressor(**kw)


def xgb_rows(ctx, valid, A: int, fixed, mut: str | None = None):
    """Строки якоря A. ES: обучение t⁺ ≤ 31.12.(A−2), блок = пары года даты A−1 с t⁺ ≤ 31.12.(A−1). Без ES: все пары t⁺ ≤ 31.12.(A−1).
    mut: 'es_in_train' (№ 99: блок ES входит в обучение), 'year_not_tp' (№ 228: граница по году даты, не по t⁺)."""
    tp, yr = ctx.tp, ctx.year
    if fixed is None:
        tr = (tp <= end_of(A - 2)) & valid
        va = (yr == A - 1) & (tp <= end_of(A - 1)) & valid
        if mut == "es_in_train":
            tr = tr | va
        if mut == "year_not_tp":
            tr = (yr <= A - 2) & valid
        return np.flatnonzero(tr), np.flatnonzero(va)
    tr = (tp <= end_of(A - 1)) & valid
    if mut == "year_not_tp":
        tr = (yr <= A - 1) & valid
    return np.flatnonzero(tr), None


def xgb_fit_n(X, t, tr, va, hp, seed, fixed, cap):
    if fixed is None:
        m = xgb_make(hp, seed, cap, True)
        m.fit(X[tr], t[tr], eval_set=[(X[va], t[va])], verbose=False)
        return m, int(m.best_iteration) + 1
    m = xgb_make(hp, seed, fixed, False)
    m.fit(X[tr], t[tr], verbose=False)
    return m, int(fixed)


def total_gain(m, n: int, ncols: int) -> np.ndarray:
    g = np.zeros(ncols)
    for k, v in m.get_booster()[:int(n)].get_score(importance_type="total_gain").items():
        g[int(k[1:])] = v
    return g


def topk(gain: np.ndarray, k: int) -> np.ndarray:
    order = sorted(range(len(gain)), key=lambda i: (-gain[i], i))
    return np.array(sorted(order[:k]))


def xgb_series(ctx, cols: list, hp: dict, seed: int, fixed, cap: int, refit: int, k: int | None = None, mut: str | None = None, years=DEV_YEARS, info=None) -> pd.DataFrame:
    """Ряд dev: якорь A = 2017 + ((Y − 2017) // refit) · refit; отбор k входов (если задан) — модель важности на ТЕХ ЖЕ строках, что итоговая."""
    t = np.log(ctx.y + EPS)
    valid = np.isfinite(t)
    X = ctx.X[:, cols]
    models, parts = {}, []
    for Y in years:
        A = 2017 + ((Y - 2017) // refit) * refit
        if A not in models:
            sel = np.arange(X.shape[1])
            tr, va = xgb_rows(ctx, valid, A, fixed, mut)
            if k is not None and k < X.shape[1]:
                if mut == "imp_all":  # утечка: важность по всей выборке до 2021
                    ri = np.flatnonzero(valid & (ctx.year <= 2021))
                    n0 = fixed or 100
                    m0, n0 = xgb_fit_n(X, t, ri, None, hp, seed, n0, cap)
                else:
                    m0, n0 = xgb_fit_n(X, t, tr, va, hp, seed, fixed, cap)
                sel = topk(total_gain(m0, n0, X.shape[1]), k)
            m, n = xgb_fit_n(X[:, sel], t, tr, va, hp, seed, fixed, cap)
            models[A] = (m, n, sel)
            if info is not None:
                d = m.get_booster().trees_to_dataframe()
                info.append({"A": A, "trees": n, "leaves": int(((d["Feature"] == "Leaf") & (d["Tree"] < n)).sum()), "inputs": len(sel), "sel": [int(i) for i in sel]})
        m, n, sel = models[A]
        te = np.flatnonzero(ctx.year == Y)
        assert valid[te].all()
        f = np.clip(np.exp(m.predict(X[te][:, sel], iteration_range=(0, int(n)))), EPS, None)
        parts.append(pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "rv": ctx.y[te], "f": f}))
    return pd.concat(parts, ignore_index=True)


def xgb_ctx(h: int):
    from models_v2.gl3v.t2 import ctx as C
    return C.Ctx(h, "mix", h == 1, h != 1, scope="dev")


def xgb_hp(h: int, hpkind: str, depth: int, leaves: int | None = None, nj: int = 2) -> dict:
    from models_v2.gl3v.t2 import steps
    from models_v2.gl3v.t2.spec import H0
    base = dict(H0) if hpkind == "h0" else steps.hp_json(h)
    hp = {**base, "max_depth": depth, "n_jobs": nj}
    if leaves:
        hp.update(grow_policy="lossguide", max_leaves=int(leaves))
    return hp


def xgb_cols(ctx, h: int, group: str) -> list:
    """Индексы входов группы в матрице (по именам группы из карточки базы): h1 — все 234 + rv_w0, rv_m0 исключены?  берём как у базы: input_idx."""
    from models_v2.gl3v.t2s5 import calc as xc
    cfg = xc.Cfg(h, group, 1, 1, None, 1, "h0", (42,))
    return xc.input_idx(ctx, cfg)


# ------------------------------------------------------------------------------------------ LightGBM
def lgb_series(seed: int, n_trees: int, years=DEV_YEARS, mat=None, mut: str | None = None, info=None) -> pd.DataFrame:
    """База T3S4.h5.K2: режим fit (без ES), F15, refit 2; кандидат — число деревьев n_trees."""
    import lightgbm as lgb
    from models_v2.gl3v.t3 import eng
    from models_v2.gl3v.t3s2 import spec as S2
    from models_v2.gl3v.t3s3 import fit as f3
    from models_v2.gl3v.t3s4 import fit as lf
    spec, names, Rr = S2.spec_of(f3.STATE)
    assert Rr == 2 and names is None
    pr, X, y, cols = mat or eng.matrix(lf.H, spec["feat"], "full")
    idx = lf.sel_idx(cols, "F15")
    Xs = X[:, idx]
    models, parts = {}, []
    for Y in years:
        A = f3.model_year(Y, 2)
        if A not in models:
            fit, es, _, _ = eng.make_split(pr, A, spec)
            if mut == "fit_all_closed":  # обучение до конца года A−1 (шире, чем по спецификации) — контроль чувствительности
                fit = pr.index[(pr["tp"] <= pd.Timestamp(A - 1, 12, 31))].to_numpy()
            m = lgb.LGBMRegressor(**lf.params(spec, seed, A, n_trees)).fit(Xs[fit], y[fit])
            assert m.booster_.num_trees() == n_trees
            models[A] = m
            if info is not None:
                info.append({"A": A, "trees": m.booster_.num_trees(), "n_fit": int(len(fit)), "fit_tp_max": str(pr.loc[fit, "tp"].max().date())})
        te = pr.index[pr["date"].dt.year == Y].to_numpy()
        f = np.clip(np.exp(models[A].predict(Xs[te])), EPS, None)
        parts.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": pr.loc[te, "ticker"].to_numpy(), "rv": pr.loc[te, "y"].to_numpy(), "f": f}))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------ HAR-J
def harj_series(rv: str, jt: str = "share22", jump: bool = True, years=DEV_YEARS) -> pd.DataFrame:
    """h = 22, свободные члены по бумагам (fe), КЛ0, якорь = год теста; обучение — пары с годом даты < Y − 1 (правило diss, как у базы), МНК lstsq на [X | дамми бумаг]."""
    from models_v2.gl3v.t1c10 import c10_feat as F10
    from models_v2.gl3v.t1s3 import s3_calc as C3
    from models_v2.gl3v.common import data
    p = C3.panel("dev")
    assert (p.index == np.arange(len(p))).all()
    X0, ok = F10.build22(p, "J1b")
    d, w, m, js = X0[:, 0], X0[:, 1], X0[:, 2], X0[:, 3]
    cols = {"dwm": [d, w, m], "w_m": [w, m], "d_wm": [d, w + m], "wm": [w + m], "sum": [d + w + m]}[rv]
    if jump:
        cols = cols + [js]
    X = np.column_stack(cols)
    pr = data.pairs(p, 22)
    tk = p["ticker"].to_numpy()
    ts = np.unique(tk)
    parts = []
    for Y in years:
        tr = pr.index[(pr["date"].dt.year < Y - 1).to_numpy() & ok[pr.index.to_numpy()]].to_numpy()
        yl = np.log(pr.loc[tr, "y"].to_numpy() + EPS)
        Z = np.hstack([X[tr], (tk[tr][:, None] == ts[None, :]).astype(float)])
        b, *_ = np.linalg.lstsq(Z, yl, rcond=None)
        te = pr.index[(pr["date"].dt.year == Y).to_numpy()].to_numpy()
        assert ok[te].all()
        ic = pd.Series(b[X.shape[1]:], index=ts)
        lnf = X[te] @ b[:X.shape[1]] + ic.reindex(tk[te]).to_numpy()
        parts.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "rv": pr.loc[te, "y"].to_numpy(), "f": np.clip(np.exp(lnf), EPS, None)}))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------ чтение рядов автора / баз (parquet), сверка
def read_pq(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp("2021-12-31"))])
    d["date"] = pd.to_datetime(d["date"])
    rv = next(c for c in ("rv", "y", "rv_actual") if c in d.columns)
    f = next(c for c in ("f_s0", "f", "F", "rv_pred") if c in d.columns)
    out = d.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]].copy()
    return out[out["date"].dt.year >= 2017].reset_index(drop=True)


def cmp_frames(mine: pd.DataFrame, theirs: pd.DataFrame) -> dict:
    """Сверка прогнозов на общих ключах: число строк, max |Δf|/f, побитное совпадение."""
    m = mine.merge(theirs, on=["date", "ticker"], suffixes=("_m", "_t"))
    rel = np.abs(m["f_m"] - m["f_t"]) / m["f_t"]
    return {"n_mine": len(mine), "n_theirs": len(theirs), "n_common": len(m), "max_rel": float(rel.max()), "n_bitwise": int((m["f_m"] == m["f_t"]).sum()),
            "n_diff_gt_1e-9": int((rel > 1e-9).sum())}
