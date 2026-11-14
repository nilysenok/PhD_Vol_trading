"""S-TA, лист TA-CORE (`docs/otchety/harj_struct/S_TA_SPEC.md` разд. 2, 4, 10; рекурсия — `TA_AUDIT.md` разд. 1.2).
Доверие X1 над C S-RCK с забыванием fixed share в часах торговой активности: α_eff = α (a = 1) или 1 − (1 − α)^a. Виды `KINDS`: TA1 (a ≡ 1 = S-RCK), TA (a_clock на t⁺),
TAC (ā: среднее a окна выбора α состояния на начало месяца), TAP (a_shift на t⁺), TAX (сдвиг логита π TA1 на b·ln a_d, b — из 5 точек помесячно).
Заморожено: C, β, refit_date — `rck.parquet`; M, s — x1; gap — `w5g.parquet`; активность — `AM/act.parquet` (не пересчитывается). Пара входит в состояние в первый день d с t⁺ ≤ d.
Реальная RV читается только при `inputs(rv=True)` (проверка вложения на S-RCK, TA-RUN). Прогнозов, реестра, CHECKPOINT модуль не пишет.
Запуск проверок (только чтение): `python3 -W ignore -m models_v2.s18.ta_core --check-nest | --check-pit | --check-known | --check-inputs` (код — `ta_core_chk.py`, `ta_core_pit.py`)."""
from __future__ import annotations

import bisect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s11.v4_ntp_state import combine, qlike

ROOT = Path(__file__).resolve().parents[2]
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
ACT = ROOT / "data/regen/harj_struct/AM/act.parquet"
X1S = (ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/fwd/models/new/x1.parquet")
W5G = ROOT / "data/regen/harj_x1/W5/w5g.parquet"
GRID, VAL, A_DEF, EPS = (0.01, 0.02, 0.05), 126, 0.02, 1e-12
BGRID = (0.0, -0.25, 0.25, -0.5, 0.5)
KINDS = {"TA1": "one", "TA": "a", "TAC": "abar", "TAP": "ash", "TAX": "one"}  # вид -> источник часов


def alpha_eff(a: float, m: float) -> float:
    """α при m = 1 (ветка обязательна: 1 − (1 − α)¹ ≠ α в плавающей точке), иначе 1 − (1 − α)^m."""
    return a if m == 1.0 else 1.0 - (1.0 - a) ** m


def windows(s, ncl, mstart) -> dict:
    """Окна выбора на первый день месяца i: (i, k) — последние VAL закрытых пар состояния k (закрыто к дню i: первые ncl[i] пар); (i, 2) — последние VAL закрытых пар всех состояний."""
    win = {}
    for i in np.flatnonzero(mstart):
        c = int(ncl[i])
        for k in (0, 1):
            win[(int(i), k)] = np.flatnonzero(np.asarray(s[:c]) == k)[-VAL:]
        win[(int(i), 2)] = np.arange(max(0, c - VAL), c)
    return win


def make_inp(d, tp, M, C, s, beta, on, a, ash, q) -> dict:
    """Входы рекурсии из массивов (боевые и синтетические). ncl[i] — число пар с t⁺ ≤ d_i (tp не убывает); пара j входит в день i = j + 1 на D_M."""
    d, tp = np.asarray(d, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    if not (np.diff(tp.astype(np.int64)) >= 0).all():
        raise SystemExit("t_plus не возрастает")
    mi = pd.DatetimeIndex(d)
    key = mi.year.to_numpy() * 100 + mi.month.to_numpy()
    mstart = np.r_[True, key[1:] != key[:-1]]
    ncl = np.searchsorted(tp, d, side="right")
    s = np.asarray(s).astype(int)
    return dict(d=d, t_plus=tp, n=len(d), M=np.asarray(M, float), C=np.asarray(C, float), s=s, beta=np.asarray(beta, float), on=np.asarray(on, bool),
                a=np.asarray(a, float), ash=np.asarray(ash, float), q=np.asarray(q, float), mstart=mstart, ncl=ncl, win=windows(s, ncl, mstart))


def _need(v, dates, what):
    bad = np.flatnonzero(~np.isfinite(v))
    if len(bad):
        raise SystemExit("нет активности %s на %s (Д4: без подстановки)" % (what, pd.Timestamp(dates[bad[0]]).date()))
    return v


def inputs(rv=None) -> dict:
    """Замороженные входы. rv=None — без RV (синтетика); rv=True — реальная RV из x1; массив — своя RV (для проверок)."""
    rck = pd.read_parquet(RCK, columns=["d", "t_plus", "C", "beta_gap", "refit_date"])
    cols = ["d", "M", "s"] + (["rv"] if rv is True else [])
    x1 = pd.concat([pd.read_parquet(p, columns=cols) for p in X1S]).sort_values("d").reset_index(drop=True)
    w5 = pd.read_parquet(W5G, columns=["d", "gap"])
    act = pd.read_parquet(ACT, columns=["a_clock", "a_shift"])
    d, tp = pd.DatetimeIndex(rck["d"]), pd.DatetimeIndex(rck["t_plus"])
    if not (d.equals(pd.DatetimeIndex(x1["d"])) and d.equals(pd.DatetimeIndex(w5["d"]))):
        raise SystemExit("даты rck, x1, w5g не совпадают")
    on = (w5["gap"].to_numpy(int) == 1) & rck["refit_date"].notna().to_numpy()
    g = lambda col, idx: _need(act[col].reindex(idx).to_numpy(float), idx, col)  # noqa: E731
    X = make_inp(d.values, tp.values, x1["M"], rck["C"], x1["s"], rck["beta_gap"], on, g("a_clock", tp), g("a_shift", tp), np.log(g("a_clock", d)))
    if rv is True:
        X["rv"] = x1["rv"].to_numpy(float)
    elif rv is not None:
        X["rv"] = np.asarray(rv, float)
    return X


def recurse(qc, qm, s, ncl, alpha_day, mult=None):
    """Один проход (эталон — `ta_spec_chk.ta_pass_ref`): η = 1/медиана пула потерь вошедших пар; lg_k −= η(ℓ_C − ℓ_M); lg_k ← logit((1 − α_eff)σ(lg_k) + α_eff/2).
    alpha_day(i) -> (α_N, α_E); mult(i, j, k) -> показатель часов пары j (None — исходный X1). -> (π по состояниям (n, 2), α_eff дня (n,), NaN без новых пар)."""
    n, lg, pool, eta, prev = len(qc), [0.0, 0.0], [], np.nan, 0
    pis, aeff = np.empty((n, 2)), np.full(n, np.nan)
    for i in range(n):
        new = range(prev, max(prev, int(ncl[i])))
        prev = new.stop
        for j in new:
            bisect.insort(pool, qc[j])
            bisect.insort(pool, qm[j])
        if pool:
            eta = 1.0 / max(0.5 * (pool[len(pool) // 2] + pool[(len(pool) - 1) // 2]), EPS)
        al, ae = alpha_day(i), []
        for j in new:
            k = int(s[j])
            lg[k] -= (eta if np.isfinite(eta) else 0.0) * (qc[j] - qm[j])
            a = al[k] if mult is None else alpha_eff(al[k], mult(i, j, k))
            ae.append(a)
            lg[k] = float(logit((1.0 - a) * expit(lg[k]) + a / 2.0))
        if ae:
            aeff[i] = float(np.mean(ae))
        pis[i] = expit(lg)
    return pis, aeff


def run(rv, M, C, X, mult):
    """Выбор α как X1: полный проход для каждого α сетки (тот же α_eff), помесячный argmin по окну пар состояния; ничья — первый; пар нет — A_DEF. -> (π, α (n, 2), α_eff)."""
    n, s, ix = X["n"], X["s"], np.arange(X["n"])
    qc, qm = qlike(rv, C), qlike(rv, M)
    loss = {a: qlike(rv, combine(M, C, recurse(qc, qm, s, X["ncl"], lambda i, a=a: (a, a), mult)[0][ix, s])) for a in GRID}
    cur, al = [A_DEF, A_DEF], np.empty((n, 2))

    def alpha_day(i):
        if X["mstart"][i]:
            for k in (0, 1):
                js = X["win"][(i, k)]
                cur[k] = A_DEF if not len(js) else GRID[int(np.argmin([float(np.mean(loss[a][js])) for a in GRID]))]
        al[i] = cur
        return tuple(cur)

    pis, aeff = recurse(qc, qm, s, X["ncl"], alpha_day, mult)
    return pis[ix, s], al, aeff


def abar_of(X) -> np.ndarray:
    """ā_{k,m} (n, 2): среднее a_{t⁺} по окну выбора α состояния k на первый день месяца (закрытые к нему пары); пар нет — 1; постоянно в месяце."""
    out, cur = np.ones((X["n"], 2)), [1.0, 1.0]
    for i in range(X["n"]):
        if X["mstart"][i]:
            cur = [float(np.mean(X["a"][X["win"][(i, k)]])) if len(X["win"][(i, k)]) else 1.0 for k in (0, 1)]
        out[i] = cur
    return out


def tilt(rv, M, C, X, pi):
    """S-TAX: π̃ = σ(logit π + b_m·ln a_d); b_m ∈ BGRID — argmin средней ℓ(RV, combine(M, C, π̃)) по окну (i, 2); ничья — первый; пар нет — 0; b = 0 — π побитно. -> (π̃, b по дням)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lgb = logit(pi)
        L = {b: qlike(rv, combine(M, C, pi if b == 0.0 else expit(lgb + b * X["q"]))) for b in BGRID}
        bday, cur = np.zeros(X["n"]), 0.0
        for i in range(X["n"]):
            if X["mstart"][i]:
                js = X["win"][(i, 2)]
                cur = 0.0 if not len(js) else BGRID[int(np.argmin([float(np.mean(L[b][js])) for b in BGRID]))]
            bday[i] = cur
        return np.where(bday == 0.0, pi, expit(lgb + bday * X["q"])), bday


def final(M, C, pi, X) -> np.ndarray:
    """F = X1·e^β в днях gap = 1 с refit_date ≠ NaT (X["on"]), иначе X1 побитно."""
    x1 = combine(M, C, pi)
    return np.where(X["on"], x1 * np.exp(X["beta"]), x1)


def series(kind, rv, M=None, C=None, inp=None) -> dict:
    """Ряд вида kind ∈ KINDS над RV `rv` (реальная или синтетическая Y) и экспертами M, C (по умолчанию — замороженные). -> dict(pi, X1, F, alpha (n, 2), alpha_eff, b, abar (n, 2))."""
    X = inputs() if inp is None else inp
    M = X["M"] if M is None else np.asarray(M, float)
    C = X["C"] if C is None else np.asarray(C, float)
    rv, src, n = np.asarray(rv, float), KINDS[kind], X["n"]
    abar = abar_of(X) if src == "abar" else np.ones((n, 2))
    mult = {"one": None, "a": lambda i, j, k: X["a"][j], "ash": lambda i, j, k: X["ash"][j], "abar": lambda i, j, k: abar[i, k]}[src]
    pi, al, aeff = run(rv, M, C, X, mult)
    b = np.zeros(n)
    if kind == "TAX":
        pi, b = tilt(rv, M, C, X, pi)
    return dict(pi=pi, X1=combine(M, C, pi), F=final(M, C, pi, X), alpha=al, alpha_eff=aeff, b=b, abar=abar)


def main(argv: list) -> int:
    """Проверки гейтов C.G1–C.G4 (только чтение); проверяются именно этот модуль и его `series` (боевой путь, № 182 в)."""
    from models_v2.s18 import ta_core_chk

    return ta_core_chk.main(argv, sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
