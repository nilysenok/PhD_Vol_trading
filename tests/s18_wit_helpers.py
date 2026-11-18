"""W14-IT, тестировщик: общие помощники для `tests/test_s18_wit_*.py` (тестов в этом файле нет).
- Модули `wit_{core,syn,pre,chk,run}` — `T, S, P, CH, RUN`. Мутанты: переменная `WIT_MUT_DIR` — каталог с копиями `wit_*.py` (вне дерева); при заданной переменной ВСЕ пять модулей
  перезагружаются из каталога (нет копии — из дерева) под теми же именами, поэтому мутант виден всем остальным модулям.
- Независимые оракулы на чистом Python (`math`, `scipy.brentq`), без кода пилота: `ref_u` (бисекция по h(u)), `ref_u_brent`, `J_ref`, `ref_chain_it` (цепочка IT по CARD.md разд. 1–4).
- Seeds тестов — только 94400–94499; проверочные 94700–94999 не вызываются. Реальная RV не читается. Боевые `IT/FREEZE.json`, `ADMIT.*`, выход `W14/IT` не создаются: пути подменяются на tmp (`patch_paths`), сторож `real_state`."""
import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402,F401  (первым, № 152)
from scipy.optimize import brentq  # noqa: E402
from scipy.special import xlogy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
MUT = os.environ.get("WIT_MUT_DIR")
SLOW = os.environ.get("WIT_SLOW") == "1"
NAMES = ("core", "syn", "pre", "chk", "run")
SEEDS = range(94400, 94500)


def modpath(n: str) -> Path:
    p = Path(MUT) / ("wit_%s.py" % n) if MUT else None
    return p if p is not None and p.exists() else ROOT / "models_v2/s18" / ("wit_%s.py" % n)


def _load():
    pkg = importlib.import_module(PKG)
    if MUT:
        for n in NAMES:
            full = PKG + ".wit_" + n
            spec = importlib.util.spec_from_file_location(full, modpath(n))
            m = importlib.util.module_from_spec(spec)
            sys.modules[full] = m
            setattr(pkg, "wit_" + n, m)
            spec.loader.exec_module(m)
    return [importlib.import_module(PKG + ".wit_" + n) for n in NAMES]


T, S, P, CH, RUN = _load()
K, GS = T.K, S.S
_INP = {}


def inp() -> dict:
    if "i" not in _INP:
        _INP["i"] = K.inputs_syn()
    return _INP["i"]


def seed_ok(seed: int) -> None:
    assert seed in SEEDS, "сторож: seed %d вне тестового диапазона 94400–94499" % seed


# ---- независимые оракулы шага ----
def _ex(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _lg(p):
    return math.log(p / (1.0 - p))


def lnf(p, lnB, lnC, k):
    return (1.0 - p) * lnB + p * lnC + k


def hu(u, uq, lnY, lnB, lnC, k, eta):
    """h(u) = J'(expit u): условие первого порядка в координате u = logit p (CARD разд. 2.2)."""
    return (lnC - lnB) * (1.0 - math.exp(lnY - lnf(_ex(u), lnB, lnC, k))) + (u - uq) / eta


def _bracket(uq, lnY, lnB, lnC, k, eta):
    G = abs(lnC - lnB) * (1.0 + max(math.exp(lnY - lnf(0.0, lnB, lnC, k)), math.exp(lnY - lnf(1.0, lnB, lnC, k))))
    return uq - eta * G - 1.0, uq + eta * G + 1.0


def ref_u(uq, lnY, lnB, lnC, k, eta) -> float:
    """Чистая бисекция по h(u) на широкой скобке (200 делений)."""
    if lnC == lnB or not (math.isfinite(eta) and eta > 0):
        return float(uq)
    lo, hi = _bracket(uq, lnY, lnB, lnC, k, eta)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if hu(mid, uq, lnY, lnB, lnC, k, eta) > 0 else (mid, hi)
    return 0.5 * (lo + hi)


def ref_u_brent(uq, lnY, lnB, lnC, k, eta) -> float:
    if lnC == lnB or not (math.isfinite(eta) and eta > 0):
        return float(uq)
    lo, hi = _bracket(uq, lnY, lnB, lnC, k, eta)
    return float(brentq(hu, lo, hi, args=(uq, lnY, lnB, lnC, k, eta), xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500))


def J_ref(p, q, eta, lnY, lnB, lnC, k):
    """J(p) = L(p) + KL(Ber(p)‖Ber(q))/η — явные формулы."""
    p = np.asarray(p, float)
    lf = (1.0 - p) * lnB + p * lnC + k
    r = np.exp(lnY - lf)
    return r - (lnY - lf) - 1.0 + (xlogy(p, p / q) + xlogy(1.0 - p, (1.0 - p) / (1.0 - q))) / eta


def cases(rng, n, wide=True):
    """Случайные входы (uq, lnY, lnB, lnC, κ, η) как списки; |lnY − ln F| ≲ 12 (без переполнения math.exp)."""
    lnB, c = rng.normal(0, 0.3, n), rng.normal(0, 0.4, n) * np.where(rng.random(n) < 0.05, 5.0, 1.0) * (1.0 if wide else 0.5)
    kap = np.where(rng.random(n) < 0.2, rng.uniform(-0.3, 0.3, n), 0.0)
    q = rng.uniform(0.005, 0.995, n)
    uq, eta = np.log(q / (1 - q)), rng.uniform(0.1, 30.0, n)
    lnY = lnB + rng.uniform(0, 1, n) * c + kap + rng.normal(0, 1.2 if wide else 0.5, n) + (np.where(rng.random(n) < 0.02, rng.choice([-9.0, 9.0], n), 0.0) if wide else 0.0)
    return uq, lnY, lnB, lnB + c, kap, eta


# ---- малые входы и независимая цепочка IT ----
def mini(n=60, seed=94410, gaps=True):
    """d, t⁺ (следующий день или через один), s, B, C, κ, on, η (первые NaN), α, Y = F_истинное·Z."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n + 5).to_numpy("datetime64[ns]")
    step = np.where(rng.random(n) < 0.25, 2, 1) if gaps else np.ones(n, int)
    tp = d[np.minimum(np.arange(n) + step, n + 4)]
    d = d[:n]
    s = rng.integers(0, 2, n)
    B = np.exp(rng.normal(0, 0.3, n))
    C = B * np.exp(rng.normal(0, 0.25, n))
    on = rng.random(n) < 0.3
    kap = np.where(on, rng.uniform(0.05, 0.3, n), 0.0)
    eta = rng.uniform(1.0, 8.0, n)
    eta[:3] = np.nan
    a0, a1 = rng.choice([0.01, 0.02, 0.05], n), rng.choice([0.01, 0.02, 0.05], n)
    Z = np.exp(0.5 * rng.standard_normal(n) - 0.125)
    pt = np.where(s == 0, 0.75, 0.3)
    X = np.exp((1.0 - pt) * np.log(B) + pt * np.log(C))
    return dict(Y=np.where(on, X * np.exp(kap), X) * Z, B=B, C=C, s=s, d=d, tp=tp, kappa=kap, on=on, eta=eta, a0=a0, a1=a1)


def call(T_, m, step="it", **over):
    a = dict(m, **over)
    return T_.pass_(a["Y"], a["B"], a["C"], a["s"], a["d"], a["tp"], a["kappa"], a["on"], a["eta"], a["a0"], a["a1"], step)


def ref_chain_it(Y, B, C, s, d, tp, kappa, on, eta, a0, a1, solver=ref_u) -> dict:
    """Цепочка IT по CARD.md разд. 1–4 на чистом Python: пара j входит в день i, когда t⁺_j ≤ d_i; q = состояние цепочки s_j перед парой; шаг — `solver`; затем подмешивание α_i."""
    n = len(Y)
    order = sorted(range(n), key=lambda j: (tp[j], j))
    lg, ptr = [0.0, 0.0], 0
    out = {k: np.full(n, np.nan) for k in ("pi", "pi0", "pi1", "F_issued", "u_q", "u_star")}
    for i in range(n):
        a, e = (a0[i], a1[i]), (eta[i] if math.isfinite(eta[i]) else 0.0)
        while ptr < n and tp[order[ptr]] <= d[i]:
            j = order[ptr]
            ptr += 1
            assert j < i
            k = int(s[j])
            out["u_q"][j] = lg[k]
            lg[k] = solver(lg[k], math.log(Y[j]), math.log(B[j]), math.log(C[j]), float(kappa[j]) if on[j] else 0.0, e)
            out["u_star"][j] = lg[k]
            lg[k] = _lg((1.0 - a[k]) * _ex(lg[k]) + a[k] / 2.0)
        p0, p1 = _ex(lg[0]), _ex(lg[1])
        p = (p0, p1)[int(s[i])]
        X = math.exp((1.0 - p) * math.log(B[i]) + p * math.log(C[i]))
        out["pi0"][i], out["pi1"][i], out["pi"][i] = p0, p1, p
        out["F_issued"][i] = X * math.exp(kappa[i]) if on[i] else X
    return out


def close(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


def eq(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    return bool(a == b or (a != a and b != b))


# ---- сторож боевых артефактов и подмена путей ----
IT_DOC = ROOT / "docs/otchety/harj_struct/IT"
IT_OUT = ROOT / "data/regen/harj_struct/W14/IT"


def real_state() -> dict:
    """Боевые замок, допуск, эталон и выход IT: существование и sha (тесты их не создают и не меняют)."""
    ps = [IT_DOC / "FREEZE.json", IT_DOC / "ADMIT.json", IT_DOC / "ADMIT.lock"]
    out = {str(p): (p.read_bytes() if p.exists() else None) for p in ps}
    out[str(IT_OUT)] = sorted(x.name for x in IT_OUT.glob("*")) if IT_OUT.exists() else None
    return out


def patch_paths(mp, tmp, files=None):
    """Подмена боевых путей `wit_chk` на tmp: ADMIT/LOCK/FREEZE/TUNE, умолчания `path=FREEZE` (инцидент 18.11 23:43), список фиксации."""
    mp.setattr(CH, "OUTD", tmp)
    for k, v in (("ADMIT", "ADMIT.json"), ("LOCK", "ADMIT.lock"), ("FREEZE", "FREEZE.json"), ("TUNE", "TUNE.json")):
        mp.setattr(CH, k, tmp / v)
    for fn in (CH.freeze, CH.freeze_diff):
        mp.setattr(fn, "__defaults__", (tmp / "FREEZE.json",))
    if files is not None:
        mp.setattr(CH, "FILES_FIX", files)
