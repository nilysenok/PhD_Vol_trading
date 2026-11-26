"""T1: контроли перестановкой меток бумаг (C-К3b у s²_i К3e; C-К5a у свободных членов К5a и векторов β К5c).
Статистика — D1 (среднее годовых пулов QLIKE); 1000 перестановок, seed 20261126. Матрицы потерь M[y][i, j]: ряды бумаги i
с параметрами бумаги j; перестановка π даёт Σ_i M[i, π(i)] без повторной подгонки."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq, wf
from models_v2.gl3v.t1 import engine, feat, fit, runner, spec

NPERM, SEED = 1000, 20261126


def _p_value(mats: list, ns: list, d1_obs: float) -> tuple:
    rng = np.random.default_rng(SEED)
    k = mats[0].shape[0]
    perms = np.array([rng.permutation(k) for _ in range(NPERM)])
    ar = np.arange(k)
    d1 = np.mean([M[ar, perms].sum(1) / n for M, n in zip(mats, ns)], axis=0)
    return float(d1.mean()), float((1 + (d1 <= d1_obs).sum()) / (NPERM + 1))


def mats_params(cfg: dict, h: int) -> tuple:
    """M[y][i, j] для моделей со своими параметрами по бумагам (K5a: fe; K5c: eb)."""
    cfg = engine.cfg_full(cfg)
    p = engine.panel("dev")
    X, ok = feat.build(p, cfg)
    pr = data.pairs(p, h)
    tk = p["ticker"].to_numpy()
    ts = sorted(data.TICKERS)
    mats, ns = [], []
    for y in wf.STEPS["dev"]:
        st = wf.split(pr, y, 0, cfg["rule"], "Y", None)
        tr = st.train[ok[st.train]]
        mod = fit.fit(X[tr], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], cfg["het"])
        te = st.test
        M = np.zeros((len(ts), len(ts)))
        for i, ti in enumerate(ts):
            r = te[tk[te] == ti]
            for j, tj in enumerate(ts):
                c, ic = mod["t"].get(tj, mod["pool"])
                M[i, j] = evalq.qlike(pr.loc[r, "y"].to_numpy(), np.exp(fit.pred(c, ic, X[r]))).sum()
        mats.append(M)
        ns.append(len(te))
    return mats, ns


def mats_k3e(h: int) -> tuple:
    """M[y][i, j]: ряды бумаги i с множителем F_j из К3e (s²_j по бумаге j)."""
    fr = engine.forecast(engine.cfg_full({"k3": "e"}), h)
    fr = fr[fr["date"].dt.year >= 2017]
    ts, mats, ns = sorted(data.TICKERS), [], []
    for y, g in fr.groupby(fr["date"].dt.year):
        Fj = g.groupby("ticker")["F"].first().reindex(ts).to_numpy()
        M = np.zeros((len(ts), len(ts)))
        for i, ti in enumerate(ts):
            r = g[g["ticker"] == ti]
            M[i] = [evalq.qlike(r["y"].to_numpy(), np.exp(r["lnf"].to_numpy()) * f).sum() for f in Fj]
        mats.append(M)
        ns.append(len(g))
    return mats, ns


def run(name: str, h: int) -> dict:
    """name: C-K3b | C-K5a-fe | C-K5a-eb. Возвращает D1 факт, среднее по перестановкам, p, Δ контроля против К0."""
    runner.register(spec.PFX + name, {"perm": name}, h, "dev", "control")
    mats, ns = mats_k3e(h) if name == "C-K3b" else mats_params({"het": name.rsplit("-", 1)[1]}, h)
    obs = float(np.mean([np.trace(M) / n for M, n in zip(mats, ns)]))
    mean_perm, pv = _p_value(mats, ns, obs)
    k0 = runner.d1_of(engine.forecast({}, h))
    return {"control": name, "h": h, "d1_obs": obs, "d1_perm_mean": mean_perm, "p_perm": pv,
            "delta_perm_vs_k0": evalq.rel_adv(mean_perm, k0)}


def table() -> pd.DataFrame:
    return pd.DataFrame([run(n, h) for n in ("C-K3b", "C-K5a-fe", "C-K5a-eb") for h in runner.H3])
