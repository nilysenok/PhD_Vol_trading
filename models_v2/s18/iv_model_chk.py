"""Проверки листа IV-MODEL (гейты M.G1-M.G3 GATES_IV.md): синтетика, только чтение.

Мутации ловятся боевым путём: подменяются функции `iv_model` (`_feasible`, `_pen`), а вызывается `fit` / `loss`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from models_v2.s18 import iv_model as M

ROOT = Path(__file__).resolve().parents[2]
_OUT = [ROOT / "data/regen/harj_struct/IV", ROOT / "docs/otchety/harj_struct"]


def _snap() -> str:
    h = hashlib.sha256()
    for base in _OUT:
        for p in sorted(base.rglob("*")) if base.exists() else []:
            if p.is_file() and (base.name == "IV" or p.name.startswith("S_IV_")):
                h.update(str(p).encode() + p.read_bytes())
    h.update(Path(M.__file__).read_bytes())
    return h.hexdigest()[:16]


def _syn(n=400, k=4, seed=1, eff=0.15):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    theta = eff * np.array([1.0, -0.5, 0.5, 0.0, 0.2, -0.1][:k])
    u = 1.03 + X @ theta
    y = rng.gamma(10.0, 0.1, n) / u
    return y, X


def _bits(a) -> np.ndarray:
    return np.asarray(a, float).view(np.uint64)


def _finish(name: str, snap0: str, fails: list) -> int:
    if _snap() != snap0:
        fails.append("выходы или входы изменились (sha256)")
    for f in fails:
        print("FAIL:", f)
    print(f"{name} ok" if not fails else f"{name} FAIL")
    return 1 if fails else 0


def check_nest() -> int:
    s0, fails = _snap(), []
    y, X = _syn()
    k = X.shape[1]
    wc = M.fit_c(y, k)
    lnr_c, _ = M.predict_lnf(wc, X)
    ref = np.full(len(y), 0.0 - np.log(1.0 + wc[0]))
    if not np.array_equal(_bits(lnr_c), _bits(ref)) or np.any(wc[1:] != 0.0):
        fails.append("theta = 0: IV не равна IV-C побитно")
    rel = abs(float(np.exp(lnr_c[0])) / np.mean(y) - 1.0)
    print(f"IV-C: |F/F0 / mean y - 1| = {rel:.2e}")
    if rel > 1e-14:
        fails.append("IV-C != F0 mean_T(y) в закрытой форме (1e-14)")
    w0 = M.fit(y, X[:, :0], 0.0)
    if w0[0] != wc[0]:
        fails.append("fit без признаков != fit_c")
    lnr_l, _ = M.predict_lnf(M.fit_c(y, k, "log"), X, "log")
    d = float(np.max(np.abs(lnr_l - lnr_c)))
    print(f"beta = 0: max|ln F_IVL - ln F_IVC| = {d:.2e}")
    if d > 1e-14:
        fails.append("beta = 0: IV-L != IV-C (1e-14)")
    for link in ("inv", "log"):
        z, _ = M.predict_lnf(np.zeros(k + 1), X, link)
        F0 = np.linspace(0.5, 2.0, len(y))
        if not np.array_equal(_bits(F0 * np.exp(z)), _bits(F0)):
            fails.append(f"a = theta = 0 ({link}): F != F0 побитно")
    wf = M.fit(y, X, 0.3)
    if not M.loss(wf, y, X, 0.3) < M.loss(wc, y, X, 0.3):
        fails.append("подгонка не лучше IV-C по своей потере")
    return _finish("nest", s0, fails)


def _extreme(seed=7):
    """Сильный сигнал и тяжёлые хвосты: полный шаг Ньютона из нуля делает u <= 0."""
    rng = np.random.default_rng(seed)
    n = 60
    X = rng.standard_normal((n, 3))
    X[:4, 0] = [25.0, -30.0, 40.0, -20.0]
    u = np.clip(1.0 + 0.04 * X[:, 0] + 0.1 * X[:, 1], 0.4, None)
    y = rng.gamma(20.0, 0.05, n) / u
    y[:4] = [8.0, 0.02, 9.0, 0.02]
    return y, X


def check_feas() -> int:
    s0, fails = _snap(), []
    y, X = _extreme()
    tr: list = []
    w = M.fit(y, X, 0.0, trace=tr)
    print(f"шагов {len(tr)}, min u_T по шагам: min {min(tr):.4f}, финал {np.min(M._u(w, X)):.4f}")
    if not (len(tr) > 0 and all(t > 0.0 for t in tr)) or not np.min(M._u(w, X)) > 0.0:
        fails.append("u_T <= 0 на шаге Ньютона")
    Xo = np.array([[0.0, 0, 0], [1.0, 0, 0], [-30.0, 5.0, 0], [60.0, 0, 0], [-80.0, 0, 0]]) * 0.5
    wt = np.array([0.0, 0.05, -0.04, 0.0])
    lnr, guard = M.predict_lnf(wt, Xo)
    u_raw = M._u(wt, Xo)
    print(f"выпуск: u_raw = {np.round(u_raw, 3).tolist()}, guard = {int(guard.sum())}")
    if int(guard.sum()) != int(np.sum(u_raw < 0.25)) or int(guard.sum()) == 0:
        fails.append("guard != числу дней с u < 0.25")
    if not np.all(np.isfinite(lnr)) or np.max(lnr) > -np.log(0.25) + 1e-15:
        fails.append("выпуск без подмены u = 0.25")
    keep = M._feasible
    M._feasible = lambda u: True  # IV-M1: шаг без проверки u_j > 0
    try:
        tr2: list = []
        try:
            w2 = M.fit(y, X, 0.0, trace=tr2)
            bad = any(not t > 0.0 for t in tr2) or not np.min(M._u(w2, X)) > 0.0
        except SystemExit:
            bad = True
    finally:
        M._feasible = keep
    print(f"мутант IV-M1 (без проверки u > 0) ловится: {bad}")
    if not bad:
        fails.append("мутант без проверки u > 0 не пойман")
    return _finish("feas", s0, fails)


def _num_grad(fn, w, h=1e-6):
    g = np.zeros_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w)
        e[i] = h
        g[i] = (fn(w + e) - fn(w - e)) / (2 * h)
    return g


def check_grad() -> int:
    s0, fails = _snap(), []
    y, X = _syn(300, 4, seed=3)
    rng = np.random.default_rng(11)
    for link in ("inv", "log"):
        worst = 0.0
        for _ in range(5):
            w = np.concatenate([[0.1 * rng.standard_normal()], 0.05 * rng.standard_normal(4)])
            if link == "inv":
                w[0] = abs(w[0])
            lam = 0.3
            g, H = M.grad_hess(w, y, X, lam, link)
            gn = _num_grad(lambda v: M.loss(v, y, X, lam, link), w)
            worst = max(worst, float(np.max(np.abs(g - gn) / np.maximum(1.0, np.abs(g)))))
            Hn = np.array([_num_grad(lambda v, j=j: M.grad_hess(v, y, X, lam, link)[0][j], w) for j in range(5)])
            worst = max(worst, float(np.max(np.abs(H - Hn))) / max(1.0, float(np.max(np.abs(H)))))
            if not np.min(np.linalg.eigvalsh((H + H.T) / 2)) > 0.0:
                fails.append(f"{link}: гессиан не положительно определён")
        print(f"{link}: градиент и гессиан против разностей, макс. отн. ошибка {worst:.2e}")
        if worst > 1e-7:
            fails.append(f"{link}: градиент/гессиан != разностям (1e-7)")
    w1 = np.array([0.2, 0.0, 0.0, 0.0, 0.0])
    w2 = np.array([0.7, 0.0, 0.0, 0.0, 0.0])
    dp = [M.loss(w, y, X, 5.0) - M.loss(w, y, X, 0.0) for w in (w1, w2)]
    ga = M.grad_hess(w2, y, X, 5.0)[0][0] - M.grad_hess(w2, y, X, 0.0)[0][0]
    print(f"штраф при theta = 0: {dp[0]:.1e}, {dp[1]:.1e}; d(штраф)/da = {ga:.1e}")
    if dp[0] != 0.0 or dp[1] != 0.0 or ga != 0.0:
        fails.append("a штрафуется (IV-M6)")
    keep = M._pen
    M._pen = lambda k, lam: np.full(k + 1, float(lam))  # IV-M6: a штрафуется
    try:
        caught = M.loss(w2, y, X, 5.0) - M.loss(w2, y, X, 0.0) != 0.0
    finally:
        M._pen = keep
    print(f"мутант IV-M6 (a штрафуется) ловится: {caught}")
    if not caught:
        fails.append("мутант со штрафом на a не пойман")
    Xc = X - X.mean(axis=0)
    wb = M.fit(y, Xc, 1e9)
    wc = M.fit_c(y, 4)
    print(f"lam -> inf: |a - a_C| = {abs(wb[0] - wc[0]):.2e}, max|theta| = {np.max(np.abs(wb[1:])):.2e}")
    if abs(wb[0] - wc[0]) > 1e-6 or np.max(np.abs(wb[1:])) > 1e-6:
        fails.append("lam -> inf: решение != IV-C")
    return _finish("grad", s0, fails)
