"""IV-MODEL (Ж-266), тестировщик: общие помощники. Модуль грузится из `models_v2.s18.iv_model` или из копии-мутанта по переменной IV_MODEL_PATH (scratchpad). Только чтение; в data/, docs/, реестр, CHECKPOINT не пишет."""
import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "models_v2" / "s18" / "iv_model.py"


def load():
    p = os.environ.get("IV_MODEL_PATH")
    if not p:
        return importlib.import_module("models_v2.s18.iv_model")
    spec = importlib.util.spec_from_file_location("iv_model_mut", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def apply_prep(f, Phi, idx):
    """f(S) у автора принимает либо матрицу признаков, либо индексы строк Phi (API менялся между правками, расхождение — в доклад)."""
    try:
        return f(Phi[idx])
    except IndexError:
        return f(idx)


def cli(flag, timeout=600):
    """Запуск `--check-*` как процесса; для мутанта — копия файла с корнем проекта в PYTHONPATH."""
    p = os.environ.get("IV_MODEL_PATH")
    cmd = [sys.executable, "-W", "ignore"] + (["-m", "models_v2.s18.iv_model"] if not p else [p]) + [flag]
    env = dict(os.environ, PYTHONPATH=str(ROOT), NUMBA_NUM_THREADS="1")
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def sample(n, k, seed, a=0.03, theta=None, shape=30.0):
    """Гамма-модель с обратной связью: u* = 1 + a + θ·x, y ~ Gamma(shape, 1/(shape·u*)), E[y|x] = 1/u*."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    th = np.array([0.10, -0.05, 0.04, 0.0][:k]) if theta is None else np.asarray(theta, float)
    u = 1.0 + a + X @ th
    assert u.min() > 0.3
    y = rng.gamma(shape, 1.0 / (shape * u))
    return y, X, np.concatenate([[a], th])


def u_of(w, X):
    return 1.0 + w[0] + X @ w[1:]


def ref_loss(w, y, X, lam, link):
    """Эталон потери разд. 2: inv — mean[−ln u + y u], log — mean[y e^{−η} + η]; a (b) не штрафуется."""
    pen = lam * float(np.sum(w[1:] ** 2))
    if link == "inv":
        u = u_of(w, X)
        return float(np.mean(-np.log(u) + y * u)) + pen
    eta = w[0] + X @ w[1:]
    return float(np.mean(y * np.exp(-eta) + eta)) + pen


def num_grad(f, w, h=1e-6):
    g = np.zeros_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w)
        e[i] = h
        g[i] = (f(w + e) - f(w - e)) / (2 * h)
    return g


def num_hess(f, w, h=1e-4):
    k = len(w)
    H = np.zeros((k, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = h
        H[i] = (num_grad(f, w + e, 1e-5) - num_grad(f, w - e, 1e-5)) / (2 * h)
    return (H + H.T) / 2
