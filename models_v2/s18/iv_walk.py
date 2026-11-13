"""S-IV, лист IV-SYN (`docs/otchety/harj_struct/S_IV_SPEC.md`, разд. 5, 9, 11): помесячный проход IV / IVC / IVL / IVP / IVF.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Реальной RV t⁺ не читает: y = RV/F0 и признаки Phi — аргументы (синтетика или IV-RUN).
Протокол: первый торговый день месяца D (`x1_ya_walk.month_starts`); закрытый пул P (t⁺ ≤ D, `x1_ya_walk.closed_pool`) по возрастанию t⁺;
включение |P| ≥ 630 (`r_walk.MIN_POOL`), до него F = F0 (lnr = 0); блоки `r_walk.blocks` (3 × 126); Λ = LAMS = (1; 0,3; 0,1), нулевой член — IV-C на T_b;
G_{λ,b} = mean_{V_b}[ℓ(y, F_λ,b) − ℓ(y, F_IVC,b)] (обычная QLIKE `r_loss.ell`); w_λ = #{G < 0}; допуск w ≥ 2, argmax w, ничья — больший λ; финал — на P, стандартизация по P (`iv_model.prep`).
Публичное API:
- `LAMS`, `KINDS`, `FIXLAM`, `SEED`; `decide(G, lams)` — логика `r_walk.decide(G, "blocks")` на произвольной сетке; `decide_mean(G, lams)` — правило «среднее по блокам» (абляция).
- `default_pool(tp, d, D)`; `permute_pool(Phi, d, P, seed, a)` — перестановка φ внутри календарного года пула (S-IVP, Д-4).
- `walk(y, Phi, kind, d, t_plus, lams=LAMS, rule="blocks", seed=SEED, pool_fn=None, free_a=True, fixlam=FIXLAM) -> DataFrame`: d, t_plus, lnr (ln F/F0), u_min (u дня без подмены), guard, active, lam, w_*, G_*_b*, a, theta_1…theta_K, n_train, refit.
Запуск: `python3 -W ignore -m models_v2.s18.iv_walk --check | --check-pit | --check-ctl` (код — `iv_syn_chk.py`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152; r_walk тянет torch)
import sys

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import iv_model as M
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

LAMS, FIXLAM, SEED = (1.0, 0.3, 0.1), 0.3, 20261113
KINDS = ("IV", "IVC", "IVL", "IVP", "IVF")
MIN_POOL, MIN_W, NB = RW.MIN_POOL, RW.MIN_W, RW.NB


def decide(G: dict, lams: tuple = LAMS) -> tuple:
    """G: λ → [G по блокам]. (λ*, w); λ* = 0.0 — θ = 0 (IV-C)."""
    w = {lam: sum(g < 0 for g in G[lam]) for lam in lams}
    ok = [lam for lam in lams if w[lam] >= MIN_W]
    return (max(lam for lam in ok if w[lam] == max(w[k] for k in ok)) if ok else 0.0), w


def decide_mean(G: dict, lams: tuple = LAMS) -> tuple:
    """Абляция «среднее по блокам»: min среднего G, ничья — больший λ; допуск — среднее < 0."""
    best = min(lams, key=lambda lam: (float(np.mean(G[lam])), -lam))
    return (best if float(np.mean(G[best])) < 0 else 0.0), {lam: int(np.mean(G[lam]) < 0) for lam in lams}


def default_pool(tp, d, D) -> np.ndarray:
    tp = np.asarray(tp, "datetime64[ns]")
    p = YA.closed_pool(tp, d, D)
    return p[np.argsort(tp[p], kind="stable")]


def permute_pool(Phi, d, P, seed: int, a: int) -> np.ndarray:
    """Копия Phi, где строки пула P переставлены внутри календарного года d (seed SeedSequence([seed, a])); прочие строки, y, F0 не тронуты."""
    rng, out, P = np.random.default_rng(np.random.SeedSequence([seed, a])), np.array(Phi, float), np.asarray(P)
    yr = pd.DatetimeIndex(d)[P].year.to_numpy()
    for year in np.unique(yr):
        blk = P[yr == year]
        out[blk] = np.asarray(Phi, float)[rng.permutation(blk)]
    return out


def _gains(y, Ph, P, lams, link, free_a, k) -> dict:
    G = {lam: [] for lam in lams}
    for T, V in RW.blocks(P):
        f = M.prep(Ph, T)
        XT, XV = f(T), f(V)
        base = float(RL.ell(y[V], M.predict_lnf(M.fit_c(y[T], k, link), XV, link)[0]).mean())
        for lam in lams:
            lnf = M.predict_lnf(M.fit(y[T], XT, lam, link, free_a), XV, link)[0]
            G[lam].append(float(RL.ell(y[V], lnf).mean()) - base)
    return G


def _month(y, Phi, kind, d, tp, a, days, lams, rule, seed, pool, free_a, fixlam) -> dict:
    k, nan = Phi.shape[1], float("nan")
    r = dict(active=False, lam=nan, w=(nan,) * len(lams), G=np.full((len(lams), NB), nan), a=nan, theta=np.full(k, nan),
             lnr=np.zeros(len(days)), u=np.ones(len(days)), guard=np.zeros(len(days), bool), n_train=0)
    P = np.asarray(pool(tp, d, d[a]))
    r["n_train"] = len(P)
    if len(P) < MIN_POOL:
        return r
    link = "log" if kind == "IVL" else "inv"
    Ph = permute_pool(Phi, d, P, seed, a) if kind == "IVP" else Phi
    if kind == "IVC":
        lam = 0.0
    elif kind == "IVF":
        lam = float(fixlam)
    else:
        G = _gains(y, Ph, P, lams, link, free_a, k)
        lam, w = (decide_mean if rule == "mean" else decide)(G, lams)
        r.update(w=tuple(w[x] for x in lams), G=np.array([G[x] for x in lams]))
    f = M.prep(Ph, P)
    wv = M.fit_c(y[P], k, link) if (lam == 0.0 and kind != "IVF") else M.fit(y[P], f(P), lam, link, free_a)
    X = f(days)
    lnr, g = M.predict_lnf(wv, X, link)
    u = np.exp(-lnr) if link == "log" else 1.0 + wv[0] + X @ wv[1:]
    r.update(active=True, lam=lam, a=float(wv[0]), theta=np.asarray(wv[1:], float).copy(), lnr=lnr, u=u, guard=g)
    return r


def walk(y, Phi, kind, d, t_plus, lams=LAMS, rule="blocks", seed=SEED, pool_fn=None, free_a=True, fixlam=FIXLAM) -> pd.DataFrame:
    if kind not in KINDS:
        raise SystemExit("iv_walk: неизвестный вид %r" % (kind,))
    y, Phi, d, lams = np.asarray(y, float), np.asarray(Phi, float), pd.DatetimeIndex(d), tuple(lams)
    n, k, tp = len(y), Phi.shape[1], np.asarray(t_plus, "datetime64[ns]")
    if Phi.shape[0] != n or len(d) != n or len(tp) != n:
        raise SystemExit("iv_walk: длины y, Phi, d, t_plus не равны")
    starts = YA.month_starts(d)
    col = dict(lnr=np.zeros(n), u_min=np.ones(n), guard=np.zeros(n, bool), active=np.zeros(n, bool), lam=np.full(n, np.nan), a=np.full(n, np.nan),
               n_train=np.zeros(n, int), th=np.full((n, k), np.nan), w=np.full((n, len(lams)), np.nan), G=np.full((n, len(lams) * NB), np.nan))
    refit = np.empty(n, "datetime64[ns]")
    for a, b in zip(starts, starts[1:] + [n]):
        days = np.arange(a, b)
        r = _month(y, Phi, kind, d, tp, a, days, lams, rule, seed, pool_fn or default_pool, free_a, fixlam)
        for key, v in (("lnr", r["lnr"]), ("u_min", r["u"]), ("guard", r["guard"]), ("active", r["active"]), ("lam", r["lam"]), ("a", r["a"]),
                       ("n_train", r["n_train"]), ("th", r["theta"]), ("w", r["w"]), ("G", r["G"].ravel())):
            col[key][a:b] = v
        refit[a:b] = np.datetime64(d[a])
    df = pd.DataFrame(dict(d=d, t_plus=tp, lnr=col["lnr"], u_min=col["u_min"], guard=col["guard"], active=col["active"], lam=col["lam"]))
    for i, lam in enumerate(lams):
        df["w_%g" % lam] = col["w"][:, i]
    for i, lam in enumerate(lams):
        for b in range(NB):
            df["G_%g_b%d" % (lam, b + 1)] = col["G"][:, i * NB + b]
    df["a"] = col["a"]
    for j in range(k):
        df["theta_%d" % (j + 1)] = col["th"][:, j]
    df["n_train"], df["refit"] = col["n_train"], refit
    return df


def main(argv=None) -> int:
    from models_v2.s18 import iv_syn_chk as chk
    cmds = {"--check": chk.check_walk, "--check-pit": chk.check_pit, "--check-ctl": chk.check_ctl}
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 1 or a[0] not in cmds:
        print("usage: python3 -W ignore -m models_v2.s18.iv_walk " + " | ".join(cmds))
        return 2
    return chk.run(cmds[a[0]], a[0])


if __name__ == "__main__":
    raise SystemExit(main())
