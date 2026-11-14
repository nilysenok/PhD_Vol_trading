"""Помощник тестов TA-SYN (S_TA_SPEC разд. 5, 10): боевой `ta_syn` или копия-мутант (TA_SYN_PATH), независимые эталоны истины и меры e(F)
по формулам спецификации (не через `ta_syn`/`ta_core.recurse`), снимок файлов, которые проверка могла бы записать. Ничего не пишет в data/, docs/, CHECKPOINT (№ 145)."""
import bisect
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

import test_s18_ta_core_h as H

ROOT = H.ROOT
MUT = os.environ.get("TA_SYN_PATH")
SEED = (20261114, 269)
_c = {}


def mod():
    if "m" not in _c:
        if MUT:
            spec = importlib.util.spec_from_file_location("models_v2.s18.ta_syn", MUT)
            m = importlib.util.module_from_spec(spec)
            sys.modules["models_v2.s18.ta_syn"] = m
            spec.loader.exec_module(m)
            _c["m"] = m
        else:
            _c["m"] = importlib.import_module("models_v2.s18.ta_syn")
    return _c["m"]


def inp():
    return H.mod().inputs(None)


def noise(r, n=2198):
    from models_v2.s18 import iv_syn
    return iv_syn.noise(np.random.default_rng(np.random.SeedSequence([*SEED, r])), n, "cal")


def tilde(inp_, k):
    """Эксперты синтетики: M̃ = M; C̃ = M·(C/M)^k, при k = 1 C̃ = C побитно (ветка)."""
    M, C = inp_["M"], inp_["C"]
    return M.copy(), (C.copy() if k == 1 else M * (C / M) ** k)


def truth_own(Z, M, C, X, kind, astar=0.05, Yfix=None):
    """Эталон истины (разд. 5.1): последовательная рекурсия с фиксированным α* в обоих состояниях; в день i — π* по парам, закрытым к d_i, с их Y; F*_i; Y_i = F*_i·Z_i.
    kind: TA1 (a ≡ 1), TA (a_clock на t⁺), TAC (ā). Написан заново (не `ta_core.recurse`)."""
    n, s, tp, d = len(Z), X["s"], np.asarray(X["t_plus"]), np.asarray(X["d"])
    ncl = np.searchsorted(tp, d, side="right")
    abar = H.abar_ref(X["a"], s, d, tp) if kind == "TAC" else None
    mult = {"TA1": lambda i, j: 1.0, "TA": lambda i, j: X["a"][j], "TAC": lambda i, j: abar[i, s[j]]}[kind]
    qc, qm, Y, F = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    lg, pool, prev, eta = [0.0, 0.0], [], 0, np.nan
    for i in range(n):
        new = range(prev, max(prev, int(ncl[i])))
        prev = new.stop
        for j in new:
            bisect.insort(pool, qc[j])
            bisect.insort(pool, qm[j])
        if pool:
            eta = 1.0 / max(0.5 * (pool[len(pool) // 2] + pool[(len(pool) - 1) // 2]), 1e-12)
        for j in new:
            k = int(s[j])
            lg[k] -= (eta if np.isfinite(eta) else 0.0) * (qc[j] - qm[j])
            m = mult(i, j)
            a = astar if m == 1.0 else 1.0 - (1.0 - astar) ** m
            lg[k] = float(logit((1.0 - a) * expit(lg[k]) + a / 2.0))
        pi = float(expit(lg[int(s[i])]))
        x1 = float(np.exp((1.0 - pi) * np.log(M[i]) + pi * np.log(C[i]))) if 0.0 < pi < 1.0 else (C[i] if pi >= 1.0 else M[i])
        F[i] = x1 * np.exp(X["beta"][i]) if X["on"][i] else x1
        Y[i] = F[i] * Z[i] if Yfix is None else Yfix[i]      # Yfix — рекурсия того же вида с α* на заданных Y (аналитический разрыв)
        qc[i], qm[i] = H.ql(Y[i], C[i]), H.ql(Y[i], M[i])
    return Y, F


def gaps_own(k, r, X=None):
    """(g_1, g_C) = (e(F^cal), e(F^const)) при истинном α*: истина «скорость» с Z_r, рекурсии TA1 и TAC с α* на тех же Y (разд. 5.1); эталон."""
    X = X or inp()
    M, C = tilde(X, k)
    Y, Fs = truth_own(noise(r), M, C, X, "TA")
    return tuple(e_of(truth_own(noise(r), M, C, X, kd, Yfix=Y)[1], Fs) for kd in ("TA1", "TAC"))


def e_of(F, Fstar):
    """e(F) = mean(r − ln r − 1), r = F*/F (разд. 5.1)."""
    r = np.asarray(Fstar, float) / np.asarray(F, float)
    return float(np.mean(r - np.log(r) - 1.0))


def watch():
    """Что `--check*` ta_syn могли бы записать: S_TA_SYN.csv, CHECKPOINT.json, ALL_TRIALS.csv, TA/ (узко: параллельные агенты пишут рядом)."""
    return [ROOT / "docs/otchety/harj_struct/S_TA_SYN.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv",
            ROOT / "data/regen/harj_struct/TA"] + ([Path(os.environ["TA_WATCH_EXTRA"])] if os.environ.get("TA_WATCH_EXTRA") else [])


def snapshot():
    return H.snapshot(watch())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
