"""W13-GT, ядро (карточка `docs/otchety/harj_struct/GT/CARD.md` разд. 2, 4, 7). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, не независимое подтверждение.
Обновление доверия X1 по производной QLIKE выпущенной смеси: lg_k ← lg_k − η·g_j, g_j = (1 − Y_j/F_j)(ln C_j − ln B_j), F_j — выпущенный в день d_j (не пересчитанный); подмешивание α как у X1.
Публичное API:
- `issue(B, C, pi, kappa, on) -> (X, F)`: X = combine(B, C, π); F = X·exp(κ) при on, иначе X побитно (форма `x1_w5_gap.walk`).
- `signal_g(Y, F, B, C)`: ∂ℓ/∂π = (1 − Y/F)(ln C − ln B).
- `pass_(Y, B, C, s, d, tp, kappa, on, eta, a0, a1, signal="g"|"dl") -> dict`: один онлайн-проход, порядок операций как `de_e1_state._pass`; η, a0, a1 — массивы контроля (`E1.run`), не пересчитываются.
  signal="dl" — сигнал X1 ℓ(Y, C) − ℓ(Y, B): воспроизводит `rck.pi`, `rck.X1_R`, `rck.F` побитно (гейт P4). Сигнал "g" на реальной RV (`RealRV`) — отказ, пока `wgt_run` не вызвал `allow_real_g()` после `require`.
  Пара, закрытая в день i, с индексом j ≥ i — SystemExit; нечисловой/неположительный вход — SystemExit с датой (Д4).
- `inputs_syn()`: реальные d, t⁺, B, s, C_R, gap — БЕЗ колонки rv; `inputs_real()`: то же плюс RV (`RealRV`), κ и on из `rck`, сверка d / t⁺ / rv с `rck` побитно."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s11.v4_ntp_state import combine, qlike
from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_w3_core as W3
from models_v2.s16 import x1_w5_gap_cal as CAL

ROOT = W3.ROOT
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
ALLOW_REAL_G = [False]


class RealRV(np.ndarray):
    """Метка реальной RV: сигнал "g" на ней разрешён только после `allow_real_g()`."""


def allow_real_g() -> None:
    ALLOW_REAL_G[0] = True


def issue(B, C, pi, kappa, on) -> tuple:
    X = combine(B, C, pi)
    return X, np.where(np.asarray(on, bool), X * np.exp(np.asarray(kappa, float)), X)


def signal_g(Y, F, B, C):
    return (1.0 - np.asarray(Y, float) / np.asarray(F, float)) * (np.log(np.asarray(C, float)) - np.log(np.asarray(B, float)))


def _need_finite(d, **arrs) -> None:
    for k, a in arrs.items():
        bad = np.flatnonzero(~np.isfinite(a) | (a <= 0) if k not in ("kappa", "a0", "a1") else ~np.isfinite(a))
        if len(bad):
            raise SystemExit("%s: нечисловое или неположительное значение на %s (без подстановки)" % (k, str(np.asarray(d)[bad[0]])[:10]))


def pass_(Y, B, C, s, d, tp, kappa, on, eta, a0, a1, signal: str = "g") -> dict:
    if signal not in ("g", "dl"):
        raise SystemExit("signal ∈ {g, dl}")
    if signal == "g" and isinstance(Y, RealRV) and not ALLOW_REAL_G[0]:
        raise SystemExit("сигнал g на реальной RV отказан: нужен allow_real_g() после w1_reg.require (только wgt_run)")
    Y, B, C, kappa, eta, a0, a1 = (np.asarray(a, float) for a in (Y, B, C, kappa, eta, a0, a1))
    s, on, d = np.asarray(s).astype(int), np.asarray(on, bool), np.asarray(d)
    _need_finite(d, Y=Y, B=B, C=C, kappa=kappa, a0=a0, a1=a1)
    n = len(Y)
    qc, qm = qlike(Y, C), qlike(Y, B)
    avail = np.asarray(E1.closed_date(np.asarray(tp), d))
    order, lg, ptr = np.argsort(avail, kind="stable"), [0.0, 0.0], 0
    pis, pi, Fi, g, step, nnew, nbig = np.empty((n, 2)), np.empty(n), np.empty(n), np.full(n, np.nan), np.zeros(n), np.zeros(n, int), np.zeros(n, int)
    for i in range(n):
        new = []
        while ptr < n and avail[order[ptr]] <= d[i]:
            new.append(order[ptr])
            ptr += 1
        a = (a0[i], a1[i])
        for j in new:
            if j >= i:
                raise SystemExit("пара j = %d закрыта в день i = %d (t⁺ ≤ d_i при j ≥ i) — отказ" % (j, i))
            k = int(s[j])
            g[j] = qc[j] - qm[j] if signal == "dl" else signal_g(Y[j], Fi[j], B[j], C[j])
            e = eta[i] if np.isfinite(eta[i]) else 0.0
            step[i] -= e * g[j]
            nbig[i] += abs(e * g[j]) > 5.0
            lg[k] -= e * g[j]
            lg[k] = float(logit((1.0 - a[k]) * expit(lg[k]) + a[k] / 2.0))
        nnew[i] = len(new)
        pis[i] = expit(lg)
        pi[i] = pis[i, s[i]]
        Fi[i] = issue(B[i:i + 1], C[i:i + 1], pi[i:i + 1], kappa[i:i + 1], on[i:i + 1])[1][0]
    X, F = issue(B, C, pi, kappa, on)
    return dict(pi=pi, pi0=pis[:, 0], pi1=pis[:, 1], X=X, F=F, F_issued=Fi, g=g, step=step, n_new=nnew, nbig=nbig, eta=eta, a0=a0, a1=a1)


def _x1_frame() -> pd.DataFrame:
    parts = [pd.read_parquet(ROOT / W3.SRC[k], columns=["d", "t_plus", "M", "s"]) for k in ("x1_a", "x1_n")]
    x = pd.concat(parts, ignore_index=True).sort_values("d").reset_index(drop=True)
    x["d"], x["t_plus"] = pd.to_datetime(x["d"]), pd.to_datetime(x["t_plus"])
    if x["d"].duplicated().any() or x["t_plus"].duplicated().any():
        raise SystemExit("x1: дубль d или t⁺")
    return x


def inputs_syn() -> dict:
    """Реальные входы без колонки rv: d, t⁺, B = M, s, C = rck.C, gap^PIT. Сверка календаря с rck."""
    x = _x1_frame()
    r = pd.read_parquet(RCK, columns=["d", "t_plus", "C"])
    if not (x["d"].to_numpy() == pd.to_datetime(r["d"]).to_numpy()).all() or not (x["t_plus"].to_numpy("datetime64[ns]") == r["t_plus"].to_numpy("datetime64[ns]")).all():
        raise SystemExit("rck: d или t⁺ расходятся с окном M")
    gap = CAL.pit_table(x, CAL.load_calendar(), CAL.canonical_saturdays())["gap_pit"].to_numpy(int)
    return dict(d=x["d"].to_numpy("datetime64[ns]"), tp=x["t_plus"].to_numpy("datetime64[ns]"), B=x["M"].to_numpy(float), s=x["s"].to_numpy(int), C=r["C"].to_numpy(float), gap=gap)


def inputs_real() -> dict:
    """Реальный расчёт: окно M (`cm_layers.inputs`, читает RV) сверяется с `rck` побитно; C := rck.C; κ = β·1[on], on = gap^PIT ∧ refit_date ≠ NaT."""
    from models_v2.s18 import cm_layers as CL
    x, gap = CL.inputs()
    r = pd.read_parquet(RCK)
    same = (x["d"].to_numpy("datetime64[ns]") == r["d"].to_numpy("datetime64[ns]")).all() and (x["t_plus"].to_numpy("datetime64[ns]") == r["t_plus"].to_numpy("datetime64[ns]")).all()
    if not same or not (x["rv"].to_numpy(float) == r["rv"].to_numpy(float)).all():
        raise SystemExit("rck: d, t_plus или rv расходятся с окном M — расчёт отказан")
    on = (gap == 1) & r["refit_date"].notna().to_numpy()
    return dict(d=x["d"].to_numpy("datetime64[ns]"), tp=x["t_plus"].to_numpy("datetime64[ns]"), Y=np.asarray(r["rv"], float).view(RealRV), B=x["M"].to_numpy(float), s=x["s"].to_numpy(int),
                C=r["C"].to_numpy(float), gap=gap, on=on, kappa=np.where(on, r["beta_gap"].to_numpy(float), 0.0), rck=r)
