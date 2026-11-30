"""Независимая проверка Р8b-VABL: собственный код (не импортирует models_v2.gl3v.t4abl, t4c12.ser12, walk10, stat*).
Читает только сохранённые единицы (pickle) и ряды; данные >= 2026-03-02 не читаются; ничего в боевые каталоги не пишет."""
from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path("/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v")
T4 = ROOT / "data/regen/gl3v/T4"
TREES = (50, 100, 200, 400)
CLIP = 1.5
GBM_P = dict(objective="gamma", learning_rate=0.03, num_leaves=7, min_data_in_leaf=400, feature_fraction=0.8, lambda_l2=10.0,
             num_threads=2, deterministic=True, force_row_wise=True, verbose=-1, seed=42)
HG = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]
GROUPS = {"G4": ["r1", "r5", "r22", "rn1", "rn5", "rn22"], "G5": ["vol22", "vol250"], "G2": ["neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]}


def unit(name: str) -> dict:
    o = pickle.load(open(T4 / name, "rb"))
    return o["u"] if "u" in o else o


def bits(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


def qlike(y, lnf):
    y, lnf = np.asarray(y, float), np.asarray(lnf, float)
    r = y / np.exp(lnf)
    return r - np.log(r) - 1.0


def m17(tk, q):
    """Среднее по бумагам средней потери бумаги."""
    tk = np.asarray(tk)
    u = np.unique(tk)
    return float(np.mean([q[tk == t].mean() for t in u]))


# ---------- (42): потеря М17 и верхняя граница 90 % (циркулярный блочный бутстрап пула по датам) ----------
def rule42(date, y, h, ln_exact, ln_simple, tk, n_boot=2000, seed=0):
    qb, qa = qlike(y, ln_exact), qlike(y, ln_simple)
    loss = 100.0 * (m17(tk, qa) / m17(tk, qb) - 1.0)
    d = np.asarray(date, "datetime64[ns]")
    ud, inv = np.unique(d, return_inverse=True)
    sa = np.bincount(inv, qa)
    sb = np.bincount(inv, qb)
    n = np.bincount(inv).astype(float)
    T, block = len(ud), max(h, 10)
    rng = np.random.default_rng(seed)
    nb = -(-T // block)
    rel = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, T, nb)
        ix = ((st[:, None] + np.arange(block)[None, :]) % T).ravel()[:T]
        rel[i] = (1 - (sa[ix].sum() / n[ix].sum()) / (sb[ix].sum() / n[ix].sum())) * 100
    up = -float(np.percentile(rel, 5))
    return loss, up, bool(loss <= 0.5 and up <= 1.0)


# ---------- устойчивость ----------
def robustness(date, tk, y, ln_b, ln_v):
    qb, qv = qlike(y, ln_b), qlike(y, ln_v)
    d = np.asarray(date, "datetime64[ns]")
    yr = d.astype("datetime64[Y]").astype(int) + 1970

    def loss(mask):
        return 100.0 * (m17(tk[mask], qv[mask]) / m17(tk[mask], qb[mask]) - 1.0)

    years = {int(a): loss(yr == a) for a in np.unique(yr)}
    tl = np.array([100.0 * (qv[tk == t].mean() / qb[tk == t].mean() - 1.0) for t in np.unique(tk)])
    cm = (d >= np.datetime64("2020-02-01")) & (d <= np.datetime64("2020-04-30"))
    c20 = loss(cm)
    ok = all(v <= 1.0 for v in years.values()) and int((tl <= 2.0).sum()) >= 14 and c20 <= 1.0
    return dict(years=years, worst_year=max(years.values()), n_tick_ok=int((tl <= 2.0).sum()), crisis2020=c20, ok=bool(ok))


# ---------- деревья h1: годовой проход, свой код ----------
def _fit_pred(X, y, w, off, T, n_max):
    ds = lgb.Dataset(np.asarray(X[T], float), np.asarray(y[T], float), weight=w, init_score=np.asarray(off[T], float), free_raw_data=False)
    return lgb.train(GBM_P, ds, num_boost_round=n_max)


def _g(bst, X, n):
    return np.clip(bst.predict(np.asarray(X, float), num_iteration=n, raw_score=True), -CLIP, CLIP)


def _w(tk_sub):
    return 1.0 / np.bincount(tk_sub)[tk_sub]


def walk_trees(d, tp, tk, y, off, X, h, years, closed_plus_one=False, embargo=None, snaps=None):
    """Переоценка 1 января Y по парам t+ < 1.1.Y; 3 блока валидации по L=min(84, n//6) дат t+; обучение блока — пары с t+ < cal[idx(min t+ блока) - embargo];
    допуск >= 2 блоков из 3; выбор — наименьшее среднее выигрыша, ничья — меньше деревьев; итоговая подгонка на всём пуле года."""
    emb = h if embargo is None else embargo
    keys = [1.0 / n for n in TREES]
    eta = np.asarray(off, float).copy()
    for Y in years:
        lim = np.datetime64(f"{Y}-01-01")
        if closed_plus_one:  # мутация «закрыто + 1»: в пул входят пары с t+ = первому торговому дню года D (строго нельзя: t+ < D)
            lim = d[d >= lim].min() + np.timedelta64(1, "ns")
        P = np.flatnonzero(tp < lim)
        P = P[np.argsort(tp[P], kind="stable")]
        if len(np.unique(d[P])) < 200:
            continue
        dates = np.unique(tp[P])
        L = min(84, len(dates) // 6)
        cal = np.unique(np.concatenate([d[P], tp[P]]))
        G = {k: [] for k in keys}
        for b in range(3):
            g = dates[len(dates) - L * (3 - b): len(dates) - L * (2 - b)]
            V = P[(tp[P] >= g[0]) & (tp[P] <= g[-1])]
            i = int(np.searchsorted(cal, tp[V].min())) - emb
            T = P[tp[P] < cal[i]]
            bst = _fit_pred(X, y, _w(tk[T]), off, T, max(TREES))
            base = m17(tk[V], qlike(y[V], off[V]))
            for k, n in zip(keys, TREES):
                G[k].append(m17(tk[V], qlike(y[V], off[V] + _g(bst, X[V], n))) - base)
        win = {k: sum(v < 0 for v in G[k]) for k in keys}
        ok = [k for k in keys if win[k] >= 2]
        pick = min(ok, key=lambda k: (float(np.mean(G[k])), keys.index(k))) if ok else None
        if snaps is not None:
            snaps.append((Y, pick, win))
        if pick is None:
            continue
        n = TREES[keys.index(pick)]
        bst = _fit_pred(X, y, _w(tk[P]), off, P, n)
        te = (d >= np.datetime64(f"{Y}-01-01")) & (d < np.datetime64(f"{Y + 1}-01-01"))
        eta[te] = off[te] + _g(bst, X[te], n)
    return eta


class H1:
    """Данные h1 dev из сохранённых единиц циклов 8, 10, 12."""

    def __init__(self):
        u12, u8, u10 = unit("T4C12H1.unit_h1_O.pkl"), unit("T4C8H1.unit_h1_O.pkl"), unit("T4C10H1.unit_h1_O.pkl")
        k = u12["key"].reset_index(drop=True)
        for nm, u in (("C8", u8), ("C10", u10)):
            kk = u["key"].reset_index(drop=True)
            assert len(kk) == len(k) and (pd.to_datetime(kk["date"]).to_numpy() == pd.to_datetime(k["date"]).to_numpy()).all() and (kk["ticker"].to_numpy() == k["ticker"].to_numpy()).all(), nm
        self.key = k
        self.d = pd.to_datetime(k["date"]).to_numpy("datetime64[ns]")
        self.tp = pd.to_datetime(k["tp"]).to_numpy("datetime64[ns]")
        self.y = k["y"].to_numpy(float)
        self.tk = np.unique(k["ticker"].to_numpy(), return_inverse=True)[1]
        c = u12["col"]
        self.hh, self.x13, self.l5, self.f2f = (np.asarray(c[n], float) for n in ("b0", "x13", "l5", "f2f"))
        self.lb0, self.llin = np.asarray(u8["col"]["lb0"], float), np.asarray(u8["col"]["llin"], float)
        self.lk = np.asarray(u10["col"]["lk"], float)
        self.p5 = self.l5 + self.hh
        self.ser12 = {s: np.asarray(v, float) for s, v in u12["series"].items()}
        assert np.abs(0.5 * self.lb0 + 0.5 * self.llin - self.hh).max() < 1e-12
        self.anchor = {"hh": self.hh, "B": self.lb0, "N": self.llin, "L": 0.5 * self.f2f + 0.5 * self.llin, "J": self.lk}

    def years(self):
        return range(2017, int(pd.Timestamp(self.d.max()).year) + 1)

    def run(self, anchor="hh", drop=(), ell5=True, trees=True, **kw):
        off = self.anchor[anchor]
        if not trees:
            return off.copy()
        cols = [c for c in HG if c not in set(drop)]
        X = self.x13[:, [HG.index(c) for c in cols]]
        if ell5:
            X = np.column_stack([X, self.p5 - off])
        if X.shape[1] == 0:
            return off.copy()
        return walk_trees(self.d, self.tp, self.tk, self.y, off, X, 1, self.years(), **kw)
