"""AB, тестировщик Т-Б (не автор): помощники для `tests/test_s18_dab_syn*.py` (тестов в этом файле нет). Seeds тестов 49900…49999 (`SEEDS.md`); реальная колонка rv не читается.
- `frame()` — кадр `dab_syn.frame()` (кэш на процесс); `world(kind, seed)` — честный мир (кэш); `evaluated(kind, seed)` — честная `evaluate` с `keep` (кэш; здесь единственный вызов `dab_rule.build`, ≈ 40 с).
- `ref_gen` — НЕЗАВИСИМАЯ реализация генератора (θ(a*) по номерам столбцов 1 и 4, обрезка, m_T, метка — searchsorted, истина на информативных строках), `dab_core` / `drg_rule` не вызываются.
- `cheap_P(D, Y)` — путь выпуска без оценки: метки `drg_rule.labels(Y)`, RG^syn = F(0, 0) = `dab_core.path` (то же, что кладёт `dab_rule.build` в RG).
- `caught(scen, pairs, tag, mod)` — сценарий проходит на честном модуле и падает (AssertionError / SystemExit) на мутанте-копии `mod` (`s18_dab_helpers.mutant`; число вхождений якоря ≠ 1 — RuntimeError: ошибка теста).
- `refused(fn)`; `fake_recs` — подложенные реализации для `_w0` / `_wab`. Боевые FREEZE / ADMIT.* / ключи — сторож-снимок `s18_dab_helpers.guard`."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import s18_dab_helpers as H  # noqa: E402
from models_v2.s18 import dab_core as C  # noqa: E402
from models_v2.s18 import dab_syn as SY  # noqa: E402
from models_v2.s18 import drg_rule as GR  # noqa: E402

guard = H.guard
KINDS = {"w0": (0.0, 0.0, 0.0), "wab": (0.75, 0.75, 0.0), "wa": (0.75, 0.0, 0.0), "wb": (0.0, 0.75, 0.0), "wc": (0.0, 0.0, 0.05), "wabm": (-0.5, -0.5, 0.0)}
SEEDS = dict(w0=49900, wab=49901, wa=49902, wb=49903, wc=49904, wabm=49905, pit=49906, pit2=49907, ev0=49908, evab=49909, orc=49910)
N_D, N_S, N_INF, S0 = 2198, 918, 1548, 0.5
CAUGHT = (AssertionError, SystemExit)
_C: dict = {}


def frame() -> dict:
    if "D" not in _C:
        _C["D"] = SY.frame()
    return _C["D"]


def world(kind: str, seed: int | None = None) -> tuple:
    key = ("w", kind, SEEDS[kind] if seed is None else seed)
    if key not in _C:
        _C[key] = SY.world(frame(), kind, key[2])
    return _C[key]


def evaluated(kind: str, seed: int) -> tuple:
    """(rec, keep) честной `evaluate` на кадре: Y, mu, g, P (результат `dab_rule.build`)."""
    if ("e", kind, seed) not in _C:
        keep: dict = {}
        _C[("e", kind, seed)] = (SY.evaluate(frame(), kind, seed, keep=keep), keep)
    return _C[("e", kind, seed)]


def refused(fn) -> bool:
    try:
        fn()
    except SystemExit:
        return True
    return False


def _lme(h) -> float:
    c = float(np.max(h))
    return c + float(np.log(np.mean(np.exp(h - c))))


def _norm(hT, hR) -> np.ndarray:
    return np.clip(hR, np.min(hT), np.max(hT)) - _lme(hT)


def ref_ln(Ms: list, a: float, b: float) -> tuple:
    """(ln W, ln M) по строкам: p1, p4 × (1 + a) — столбцы 1 и 4 формы; (1 + b)·θ̂ DRe; clip по T и ln mean_T e^h — свой numpy."""
    n = Ms[0]["ctx"]["n"]
    lw, lm = np.zeros(n), np.zeros(n)
    for mo in Ms:
        w, e = mo["W"], mo["D"]
        if w is None:
            continue
        idx = np.arange(mo["a0"], mo["b0"])
        th = np.array(w["th"], float)
        th[1], th[4] = th[1] * (1.0 + a), th[4] * (1.0 + a)
        lw[idx[w["okR"]]] = _norm(w["QT"] @ th, w["QR"] @ th)
        t = (1.0 + b) * np.asarray(e["th"], float)
        lm[idx[e["okR"]]] = _norm(e["XT"] @ t, e["XR"] @ t)
    return lw, lm


def lab_ref(d, tp, v, i: int) -> bool:
    """Метка «верх» строки i: RV_d — значение пары с t⁺ = d_i (она одна, индекс < i), история — пары t⁺ < d_i (≥ 60), строго выше терциля 2/3."""
    k = int(np.searchsorted(tp, d[i], side="left"))
    if k >= i or tp[k] != d[i] or k < 60 or not np.isfinite(v[k]):
        return False
    return bool(v[k] > np.quantile(v[:k], 2.0 / 3.0))


def ref_gen(D: dict, xi: np.ndarray, a: float = 0.0, b: float = 0.0, c: float = 0.0) -> dict:
    """Независимая истина: треугольно по i (метка по Y_{<i}); на информативных строках μ = F_A e^{lnW(a*)} (ℓ ? e^{lnM(b*)} : 1), c ≠ 0: μ = RG e^{c}; иначе F_A; Y = μ exp(−σ²/2 + σξ)."""
    n, FA, inf = len(xi), D["FA"], D["inf"]
    lw, lm = ref_ln(D["Ms"], a, b)
    lw0, lm0 = ref_ln(D["Ms"], 0.0, 0.0)
    noise = np.exp(-0.5 * S0 ** 2 + S0 * xi)
    Y, mu, RG, lab = np.full(n, np.nan), np.empty(n), np.empty(n), np.zeros(n, bool)
    for i in range(n):
        lab[i] = lab_ref(D["d"], D["tp"], Y, i)
        if inf[i]:
            RG[i] = FA[i] * np.exp(lw0[i]) * (np.exp(lm0[i]) if lab[i] else 1.0)
            mu[i] = RG[i] * np.exp(c) if c else FA[i] * np.exp(lw[i]) * (np.exp(lm[i]) if lab[i] else 1.0)
        else:
            RG[i] = mu[i] = FA[i]
        Y[i] = mu[i] * noise[i]
    return dict(Y=Y, mu=mu, RG=RG, lab=lab)


def cheap_P(D: dict, Y) -> dict:
    top = np.asarray(GR.labels(D["d"], D["tp"], np.asarray(Y, np.float64))["top"], bool)
    return dict(top=top, RG=C.path(D["Ms"], top)["F"])


def caught(scen, pairs, tag: str, mod: str = "dab_syn") -> None:
    """scen(честный модуль) проходит; scen(мутант) падает AssertionError / SystemExit — иначе мутант не пойман."""
    import importlib
    scen(importlib.import_module("models_v2.s18." + mod))
    m = H.mutant(pairs, tag, mod)
    try:
        scen(m)
    except CAUGHT:
        return
    raise AssertionError("мутант %s не пойман" % tag)


def fake_recs(k: int, seed0: int, qs: dict) -> list:
    """Подложенные реализации `evaluate`: qs — {ключ: список по реализациям} для q (RG, j, a, b, c), q_mu, q_Oa, q_Ob (то же)."""
    out = []
    for r in range(k):
        rec = dict(seed=seed0 + r, kind="x", q={x: qs[x][r] for x in ("RG", "j", "a", "b", "c")}, q_mu=qs["mu"][r], q_Oa=qs["Oa"][r], q_Ob=qs["Ob"][r], x_Oa=0.1, x_Ob=0.2, fin=True, rg=[],
                   fp=dict(lab=True, RG=True, mu=True), n_S=N_S, est=dict(a=np.array([0.5]), b=np.array([0.5]), a_a=np.array([0.5]), b_b=np.array([0.5]), c_c=np.array([0.0])))
        out.append(rec)
    return out
