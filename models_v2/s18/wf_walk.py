"""W1-F, модели и помесячный проход (`docs/otchety/harj_struct/W1/F/CARD.md` разд. 2, 5): слой над S-RCK, F = F⁰·A.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Слой над S-RCK (ответ координатора 15.11).
Варианты: wf1 (W1-F1, A = (ô + ê)/(ō + ē)), wf1a (W1-F1a, ê ≡ ȳ_T), wf1b (W1-F1b, прямая QLIKE-поправка полного U), wf1c (W1-F1c, ê по z на 252 сессии раньше).
U = RV/F⁰, c_T = Q0,95(U_T); o = min(U, c), y = max(U − c, 0). ô — гамма-КПП (mean o·e^{−η} + η), ê — пуассоново КПП по y/ȳ_T (mean e^η − (y/ȳ)·η), штраф λ‖наклоны‖²; L-BFGS-B, maxiter 500, ftol 1e-10.
z̃ — стандартизация по T (ddof = 1); столбец с sd = 0 на T даёт z̃ = 0. В wf1c модель превышения подгоняется на парах T со сдвинутым z, ē — среднее подогнанного ê по ним; у строки валидации или прогноза без сдвинутого z (22 даты 2023-03-30…2023-04-28: источник — сессии 2022 вне D_M) ê = ȳ, как в абляции; если в T меньше 252 пар со сдвинутым z, ê ≡ ȳ_T на всём R (ровно wf1a) (оба — ↺ к карточке разд. 5, `W1/F/OTSTUPLENIYA.md`).
Протокол — как у R, импортом: пул `r_loss.pool_of("CK")` (t⁺ ≤ D), включение `r_walk.MIN_POOL` = 630, блоки `r_walk.blocks`, правило `r_walk.decide("blocks")`, сетка `r_walk.LAMS`; G — обычная QLIKE (`r_loss.ell`) уровня F на V_b против F⁰. λ* = 0 (нет допуска, до включения или `zero=True`) → F = F⁰ копией.
Публичное API: `VARS`, `IDS`, `OUT`; `fit(kind, Z, t, lam)`; `mult(var, D, U, T, R, lam) -> (A_R, params)`; `walk(D, var, zero=False, upto=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации (`w1_reg.require`), отказ при существующем выходе.
Запуск: python3 -W ignore -m models_v2.s18.wf_walk --run wf1|wf1a|wf1b|wf1c"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WD  # noqa: E402

VARS = {"wf1": "1", "wf1a": "a", "wf1b": "b", "wf1c": "c"}
IDS = {"wf1": "W1-F1", "wf1a": "W1-F1a", "wf1b": "W1-F1b", "wf1c": "W1-F1c"}
OUT = WD.ROOT / "data/regen/harj_struct/W1/F"
Q, K, MIN_SHIFT = 0.95, 3, 252
LAMS, LK = RW.LAMS, RW.LK
OPT = dict(maxiter=500, ftol=1e-10)


def _obj(th, X, t, lam, kind):
    eta = X @ th
    if kind == "gam":
        e = t * np.exp(-eta)
        L, g = np.mean(e + eta), X.T @ (1.0 - e) / len(t)
    else:
        e = np.exp(eta)
        L, g = np.mean(e - t * eta), X.T @ (e - t) / len(t)
    s = th.copy()
    s[0] = 0.0
    return float(L + lam * s @ s), g + 2.0 * lam * s


def fit(kind: str, Z: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    X = np.hstack([np.ones((len(Z), 1)), Z])
    th0 = np.zeros(X.shape[1])
    th0[0] = np.log(np.mean(t))
    r = minimize(_obj, th0, args=(X, np.asarray(t, float), lam, kind), jac=True, method="L-BFGS-B", options=OPT)
    if not np.all(np.isfinite(r.x)):
        raise SystemExit("подгонка %s: не конечные параметры — отказ" % kind)
    return r.x


def _std(ZT: np.ndarray, ZR: np.ndarray) -> tuple:
    mu, sd = ZT.mean(axis=0), ZT.std(axis=0, ddof=1)
    k = sd > 0
    f = lambda Z: np.where(k, (Z - mu) / np.where(k, sd, 1.0), 0.0)  # noqa: E731
    return f(ZT), f(ZR)


def _ex(Z, th):
    return np.exp(np.hstack([np.ones((len(Z), 1)), Z]) @ th)


def mult(var: str, D: dict, U: np.ndarray, T, R, lam: float) -> tuple:
    """A на строках R по подгонке на T; c, z̃, ō, ē — только по T. -> (A_R, dict параметров)."""
    kind, T, R = VARS[var], np.asarray(T, int), np.asarray(R, int)
    c = float(np.quantile(U[T], Q))
    ZT, ZR = _std(WD.z_raw(D, U, c, T), WD.z_raw(D, U, c, R))
    nan4 = np.full(K + 1, np.nan)
    if kind == "b":
        g = fit("gam", ZT, U[T], lam)
        return _ex(ZR, g) / np.mean(_ex(ZT, g)), dict(c=c, p=g, q=nan4)
    o, y = np.minimum(U[T], c), np.maximum(U[T] - c, 0.0)
    b = fit("gam", ZT, o, lam)
    oR, om = _ex(ZR, b), float(np.mean(_ex(ZT, b)))
    if kind == "a":
        yb = float(np.mean(y))
        return (oR + yb) / (om + yb), dict(c=c, p=b, q=nan4)
    hole = np.zeros(len(R), bool)
    if kind == "c":
        sT, sR = WD.z_shift(D, U, c, T), WD.z_shift(D, U, c, R)
        m, hole = ~np.isnan(sT).any(axis=1), np.isnan(sR).any(axis=1)
        if m.sum() < MIN_SHIFT:          # мало пар со сдвинутым z — превышение постоянно, ровно как в абляции wf1a
            yb = float(np.mean(y))
            return (oR + yb) / (om + yb), dict(c=c, p=b, q=nan4)
        ZT, ZR, y = *_std(sT[m], np.where(hole[:, None], 0.0, sR)), y[m]
    yb = float(np.mean(y))
    if not yb > 0:
        raise SystemExit("нет превышений над c в обучении — отказ")
    a = fit("poi", ZT, y / yb, lam)
    eR = np.where(hole, yb, yb * _ex(ZR, a))      # wf1c: строка без сдвинутого z — ê = ȳ (как в абляции), не подстановка z
    return (oR + eR) / (om + yb * float(np.mean(_ex(ZT, a)))), dict(c=c, p=b, q=a)


def walk(D: dict, var: str, zero: bool = False, upto=None) -> list:
    """[(a, b, res)] по месяцам; upto — последняя дата прогноза, после которой месяцы не считаются."""
    x, U, out = D["x"], D["rv"] / D["F0"], []
    pos = YA.month_starts(x["d"])
    for a, b in zip(pos, pos[1:] + [len(x)]):
        if upto is not None and D["d"][a] > np.datetime64(upto):
            break
        P = RL.pool_of("CK", None, x, a)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, lam=0.0, w=(np.nan,) * 3, G=np.full((3, RW.NB), np.nan), c=np.nan, n=len(P),
                   p=np.full(K + 1, np.nan), q=np.full(K + 1, np.nan), A=None)
        if res["active"] and not zero:
            G = {lam: [] for lam in LAMS}
            for T, V in RW.blocks(P):
                if D["tp"][T].max() >= D["tp"][V].min():
                    raise SystemExit("T_b содержит пару не раньше V_b — отказ")
                base = float(RL.ell(D["rv"][V], D["lnF0"][V]).mean())
                for lam in LAMS:
                    A, _ = mult(var, D, U, T, V, lam)
                    G[lam].append(float(RL.ell(D["rv"][V], D["lnF0"][V] + np.log(A)).mean()) - base)
            lam, w = RW.decide(G, "blocks")
            res.update(lam=float(lam), w=tuple(w[k] for k in LAMS), G=np.array([G[k] for k in LAMS]))
            if lam > 0.0:
                A, par = mult(var, D, U, P, np.arange(a, b), lam)
                res.update(A=A, c=par["c"], p=par["p"], q=par["q"])
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    x = D["x"]
    n = parts[-1][1]
    F, A = D["F0"][:n].copy(), np.ones(n)
    cols = {k: np.full(n, np.nan) for k in ["lam", "c", "n_train"] + ["w_" + k for k in LK] + ["G_%s_b%d" % (k, j + 1) for k in LK for j in range(RW.NB)]
            + ["p%d" % i for i in range(K + 1)] + ["q%d" % i for i in range(K + 1)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        if r["A"] is not None:
            A[a:b] = r["A"]
            F[a:b] = D["F0"][a:b] * r["A"]
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        cols["lam"][a:b], cols["c"][a:b], cols["n_train"][a:b] = r["lam"], r["c"], r["n"]
        for i, k in enumerate(LK):
            cols["w_" + k][a:b] = r["w"][i]
            for j in range(RW.NB):
                cols["G_%s_b%d" % (k, j + 1)][a:b] = r["G"][i, j]
        for i in range(K + 1):
            cols["p%d" % i][a:b], cols["q%d" % i][a:b] = r["p"][i], r["q"][i]
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F, "A": A,
                       "active": act, "refit_R": ref})
    for k, v in cols.items():
        df[k] = v
    return df


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    REG.require("F", IDS[var])
    f = OUT / (var + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = WD.load()
    df = assemble(D, var, walk(D, var))
    if len(df) != WD.N_D or not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не на 2198 датах, не конечен или ≤ 0 — запись отказана")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f, index=False)
    print("%s: записан %s, активных месяцев с λ* > 0: %d" % (IDS[var], f.name, int(df.groupby("refit_R")["lam"].first().gt(0).sum())))
    return df


def main(argv) -> int:
    if "--run" in argv:
        run(argv[argv.index("--run") + 1])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
