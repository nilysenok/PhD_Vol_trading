"""S-T-WALK (Ж-262), тестировщик: синтетический контекст и детекторы прохода `t_walk` (спец. разд. 5, 8, 11.3). Детектор — список замечаний: на честном коде пуст, на мутанте — нет.
Без сети, боевых данных и записи на диск (реальные только `rck.parquet` и признаки в `test_s18_t_walk_real.py`, на чтение). `import torch` первым (класс № 152)."""
import contextlib
import math

import torch  # noqa: I001

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW
import test_s18_t_model_h as H

torch.set_num_threads(1)
VARS = tuple(TW.IDS)
FORM = {"rckt": "T", "rcktp": "T", "rckts": "T", "rckt0": "T0", "rcdt": "DT"}


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def theta_rows(n: int, first: int = 250) -> np.ndarray:
    """θ_R по строкам: ноль до `first`, затем два разных выпущенных набора (чтобы θ месяца D отличался от θ пары j)."""
    th = np.zeros((n, 6))
    th[first:(first + n) // 2] = H.THETA_R
    th[(first + n) // 2:] = H.THETA_R * np.array([0.5, 1.2, -1.0, 2.0, 0.3, -0.7])
    return th


def ctx_syn(n: int = 1000, seed: int = 0, dl=(0.0, 0.0), form: str = "T", th=None, **kw):
    """(TCtx, D0, th): x (d, t⁺ — следующий рабочий день, C = cfg8, rv), rck-подобная таблица (θ, C, F_fr — из выпущенных θ_R строки), 𝓜_R/η_p — по строкам."""
    th = theta_rows(n) if th is None else th
    D, lv, D0 = _with_rows(n, seed, th, dl, form, kw)
    d = pd.bdate_range("2018-01-01", periods=n + 1)
    x = pd.DataFrame(dict(d=d[:-1], t_plus=d[1:], C=D0.c8, rv=D.rv))
    V = RL.view(D, lv, np.arange(n))
    lnf_fr = RL.ln_f(torch.log(torch.as_tensor(D.cr)), V).numpy()
    rck = pd.DataFrame(th, columns=list(CM.NAMES["CK"]))
    rck["C"], rck["F_fr"], rck["d"] = D.cr, np.exp(lnf_fr), d[:-1]
    return TW.TCtx(x, rck, None, lv, D), D0, th


def _with_rows(n, seed, th, dl, form, kw):
    return H.syn(n, seed, dl=dl, form=form, theta_r=th, **{k: v for k, v in kw.items() if k in ("su_sl", "sig", "jump", "pi")})


def month_at(ctx, ts: str) -> tuple:
    xd = pd.DatetimeIndex(ctx.x["d"])
    return next((a, b) for a, b in RW.month_bounds(ctx) if xd[a] >= pd.Timestamp(ts))


def spy_problems() -> list:
    """Пул, переданный в обучение месяца, = пары t⁺ ≤ D (№ 164, T-M5); форма = форме ряда."""
    ctx, _, _ = ctx_syn(900, 1)
    seen, bad = {}, []
    rec = lambda tag: (lambda c, form, P, *a, **k: seen.__setitem__(tag, (form, np.asarray(P))) or dict(n_train=len(P), lam=float("nan")))
    for var in VARS:
        a, b = month_at(ctx, "2020-12-01")
        with patched(TW, fit_month=rec("r")):
            TW.walk_variant(var, ctx, positions={a})
        form, P = seen["r"]
        want = np.flatnonzero(ctx.x["t_plus"].to_numpy() <= ctx.x["d"].to_numpy()[a])
        bad += ["%s: пул ≠ t⁺ ≤ D (%d вместо %d)" % (var, len(P), len(want))] * (not np.array_equal(P, want))
        bad += ["%s: форма %s вместо %s" % (var, form, FORM[var])] * (form != FORM[var])
    return bad


def spoil(ctx, a: int, b: int, seed: int) -> tuple:
    """Независимо от `t_walk_chk._spoil`: (A) RV пар t⁺ > D ×U(0,2; 5); (B) всё, что относится к датам ≥ b (признаки сессий, θ_R месяцев, 𝓜_R, η_p, C_R, F_fr), — мусор."""
    rng, x, D = np.random.default_rng(seed), ctx.x, ctx.D
    Dd = x["d"].to_numpy()[a]
    rvA = np.where(np.asarray(x["t_plus"], "datetime64[ns]") > np.datetime64(Dd), ctx.rv * rng.uniform(0.2, 5.0, len(ctx.rv)), ctx.rv)
    later = np.arange(len(x)) >= b
    kw = {k: getattr(D, k).copy() for k in TM.FIELDS}
    k = int(later.sum())
    kw["sl"][later], kw["zl"][later] = rng.uniform(0.0, 0.5, k), rng.normal(0.0, 3.0, k)
    kw["mr"][later], kw["ep"][later], kw["cr"][later] = rng.uniform(0.5, 3.0, k), rng.normal(0.0, 1.0, k), kw["cr"][later] * 3.0
    rck = ctx.rck.copy()
    rck.loc[later, list(CM.NAMES["CK"])] = rng.uniform(0.0, 0.5, (k, 6))
    rck.loc[later, "F_fr"] = rck.loc[later, "F_fr"] * rng.uniform(0.3, 4.0, k)
    ctxB = TW.TCtx(x, rck, None, ctx.lv, TM.TData(**kw))
    ctxB.rv, ctxB.x0 = ctx.rv, ctx.rv / np.exp(ctxB.lnf0)
    return ctx.with_rv(rvA), ctxB


KEYS = ("lam", "w", "G", "c", "m", "theta", "C")


def same(r0: dict, r1: dict) -> bool:
    return all(np.array_equal(np.asarray(r0[k]), np.asarray(r1[k]), equal_nan=True) for k in KEYS)


def pit_problems(var: str = "rckt", seeds=(0, 1)) -> list:
    """Порча RV пар t⁺ > D, признаков сессий > D и θ_R месяцев > D не меняет c, m, λ*, w, G, δ̂ и прогноз месяца D; месяц с реальным обучением."""
    form, bad = FORM[var], []
    ctx, _, _ = ctx_syn(950, 2, dl=(0.4, 0.3), form="T", su_sl=1.0, sig=0.2, jump=0.0)
    for seed in seeds:
        a, b = month_at(ctx, "2021-03-01" if seed == 0 else "2021-06-01")
        c0 = ctx.rck["C"].to_numpy(float)
        P = RL.pool_of("CK", ctx.D, ctx.x, a)
        res = [TW.fit_month(c, form, P if c is ctx else RL.pool_of("CK", c.D, c.x, a), c.dp[a:b], c0[a:b]) for c in (ctx,) + spoil(ctx, a, b, seed)]
        bad += ["PIT %s seed %d: месяц не активен" % (var, seed)] * (not res[0]["active"])
        bad += ["PIT %s seed %d: порча (RV t⁺ > D) %s, (признаки/θ_R/C_R после месяца) %s" % (var, seed, same(res[0], res[1]), same(res[0], res[2]))] * (not (same(res[0], res[1]) and same(res[0], res[2])))
    return bad


def stub_env(ctx, d_of):
    """Подмена TM.fit / predict_lnc: ln F(θ̂_λ) = ln F_R + d_of(λ, V). Возвращает (fit, predict, записи)."""
    rec = dict(calls=[], overlap=[])
    fit = lambda V, form, lam, c, m, *a, **k: rec["calls"].append((form, c, m, np.asarray(V.sel))) or [np.array([lam])]

    def predict(th, VV, form):
        lam, pi = float(th[0][0]), VV.l_pi.numpy()
        rec["overlap"].append(bool(rec["calls"][-1][3].max() >= VV.sel.min()))
        return np.log(VV.cr.numpy()) + d_of(lam, VV) / pi
    return fit, predict, rec


D_WIN, D_LOSE = math.log(2.0), -0.5
CASES_R = [
    ({0.1: [1, 0, 0], 0.01: [0, 0, 0], 0.001: [0, 1, 0]}, 0.0), ({0.1: [1, 1, 0], 0.01: [1, 1, 1], 0.001: [1, 1, 1]}, 0.01), ({0.1: [0, 0, 0], 0.01: [0, 0, 0], 0.001: [0, 0, 0]}, 0.0),
    ({0.1: [1, 1, 1], 0.01: [0, 0, 0], 0.001: [0, 0, 0]}, 0.1), ({0.1: [0, 1, 1], 0.01: [1, 0, 1], 0.001: [1, 1, 0]}, 0.1), ({0.1: [1, 0, 0], 0.01: [1, 0, 0], 0.001: [1, 0, 0]}, 0.0)]


def rule_problems(mut=None) -> list:
    """choose на заданных G: правило «≥ 2 из 3», ничья — больший λ, нет допущенных — δ = 0 (λ* = 0); T_b не пересекает V_b; G — обычная QLIKE по независимому расчёту от rck.F_fr; обучение — на T_b."""
    ctx, _, _ = ctx_syn(1000, 3)
    P, bad = np.arange(800), []
    F0 = ctx.rck["F_fr"].to_numpy(float)       # независимо от ctx.lnf0
    ctx.rv = 2.0 * F0
    ctx.rv[700] *= 20.0
    if mut is not None:
        mut(ctx)
    blk = [P[len(P) - 126 * (3 - b): len(P) - 126 * (2 - b)] for b in range(3)]
    for i, (wins, want) in enumerate(CASES_R):
        d_of = lambda lam, VV: D_WIN if wins[lam][next(k for k, v in enumerate(blk) if VV.sel[0] == v[0])] else D_LOSE
        fit, predict, rec = stub_env(ctx, d_of)
        with patched(TM, fit=fit, predict_lnc=predict):
            lam, w, G = TW.choose(ctx, "T", P)
        bad += ["случай %d: λ* %s вместо %s" % (i, lam, want)] * (lam != want)
        bad += ["случай %d: T_b пересекает V_b" % i] * any(rec["overlap"])
        for lam_k in G:
            for b, V in enumerate(blk):
                d = D_WIN if wins[lam_k][b] else D_LOSE
                x = ctx.rv[V] / F0[V]
                want_g = float(np.mean(x * (math.exp(-d) - 1.0) + d))
                bad += ["случай %d: G[%g][%d] = %.6e вместо %.6e" % (i, lam_k, b, G[lam_k][b], want_g)] * (abs(G[lam_k][b] - want_g) > 1e-10)
    return bad


def zero_problems() -> list:
    """Нулевой сигнал (RV = F_R·1 точно): δ = 0 в сетке ⇒ λ* = 0, θ = 0, C = rck.C копией побитно (θ_R = 0 в этих строках ⇒ rck.C = cfg8; пересчёт exp(ln) отличается на ulp), месяц активен."""
    th = theta_rows(1000)
    th[790:] = 0.0
    ctx, _, _ = ctx_syn(1000, 4, sig=0.0, jump=0.0, th=th)
    c0 = ctx.rck["C"].to_numpy(float)[800:860]
    r = TW.fit_month(ctx, "T", np.arange(800), np.arange(800, 860), c0)
    bad = ["λ* = %s вместо 0" % r["lam"]] * bool(r["lam"] != 0.0) + ["θ ≠ 0"] * bool(np.abs(r["theta"]).max() > 0)
    return bad + ["C ≠ rck.C побитно"] * (not np.array_equal(r["C"], c0)) + ["не активен"] * (not r["active"]) + ["theta не длины NP"] * (len(r["theta"]) != TM.NP["T"])


def incl_problems() -> list:
    """|P| = 629 — не активен (C = rck.C копией), 630 — активен."""
    ctx, _, _ = ctx_syn(900, 5)
    c0 = ctx.rck["C"].to_numpy(float)[700:760]
    out = [TW.fit_month(ctx, "T", np.arange(n), np.arange(700, 760), c0) for n in (629, 630)]
    bad = ["|P| = 629 / 630: %s" % [o["active"] for o in out]] * ([o["active"] for o in out] != [False, True])
    return bad + ["неактивный месяц: C ≠ rck.C копией"] * (not np.array_equal(out[0]["C"], c0))
