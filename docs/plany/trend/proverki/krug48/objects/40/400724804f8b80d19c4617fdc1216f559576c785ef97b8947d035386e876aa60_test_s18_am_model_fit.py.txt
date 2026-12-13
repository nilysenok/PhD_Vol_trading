"""AM-MODEL (тестировщик): старты и перезапуски fit_q, границы L-BFGS-B, `--check-*` только читают (AM-M8, М.G1/M.G2).
Старты/границы читаются через подмену `minimize` в модуле (запись аргументов), а не через внутренние имена автора."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from s18_am_model_helpers import RL, load, make_view, x0_c_m
from s18_cm_guard import guard_real_files  # noqa: F401  (autouse)

am = load()
ROOT = Path(__file__).resolve().parents[1]


def spy_fit(monkeypatch, seeds=(0, 1, 2, 3, 4), maxiter=500):
    D, V, q = make_view(150, seed=21, theta6=[0.4, 0.6, 0.1, -0.1, -0.3, 0.2])
    c, m = x0_c_m(V)
    calls = []
    real = am.minimize

    def rec(fun, x0, **kw):
        calls.append((np.array(x0, float), kw))
        return real(fun, x0, **kw)
    monkeypatch.setattr(am, "minimize", rec)
    res = am.fit_q(V, q, 1e-3, c, m, seeds=seeds, maxiter=maxiter) if seeds != (0, 1, 2, 3, 4) else am.fit_q(V, q, 1e-3, c, m, maxiter=maxiter)
    return calls, res, (V, q, c, m)


def test_starts_seed0_zero_seeds_1_to_4_normal_005_seven_numbers(monkeypatch):
    calls, _, _ = spy_fit(monkeypatch)
    assert len(calls) == 5
    assert (calls[0][0] == 0).all() and calls[0][0].shape == (7,)
    for s in (1, 2, 3, 4):
        want = np.random.default_rng(s).normal(0.0, 0.05, 7)
        want[[0, 1]] = np.clip(want[[0, 1]], 0.0, 1.0)
        assert np.array_equal(calls[s][0], want)
        assert calls[s][0][6] != 0.0                                     # 7-я координата — из того же генератора, не ноль


def test_bounds_and_method_passed_to_lbfgsb(monkeypatch):
    calls, _, _ = spy_fit(monkeypatch)
    for _, kw in calls:
        assert kw["method"] == "L-BFGS-B" and kw["jac"] is True
        assert list(kw["bounds"]) == [(0.0, 1.0)] * 2 + [(-3.0, 3.0)] * 5
        assert kw["options"]["maxiter"] == 500 and kw["options"]["ftol"] == 1e-10   # gtol — на усмотрение автора (в спеке нет)


def test_fit_returns_minimum_restart_not_last_and_mutation_caught(monkeypatch):
    D, V, q = make_view(150, seed=24, theta6=[0.4, 0.6, 0.1, -0.1, -0.3, 0.2])   # при maxiter=2 минимум — перезапуск 1 (не первый, не последний)
    c, m = x0_c_m(V)
    from scipy.optimize import minimize as real_min
    out = []

    def collect(fun, x0, **kw):
        r = real_min(fun, x0, **kw)
        out.append(r)
        return r
    monkeypatch.setattr(am, "minimize", collect)
    best = am.fit_q(V, q, 1e-3, c, m, maxiter=2)
    fs = [r.fun for r in out]
    k = int(np.argmin(fs))
    assert 0 < k < 4 and np.array_equal(best, out[k].x) and len(set(np.round(fs, 12))) > 1
    monkeypatch.setattr(am.np, "argmin", lambda a: len(a) - 1)            # мутант «последний перезапуск»
    assert not np.array_equal(am.fit_q(V, q, 1e-3, c, m, maxiter=2), out[k].x)
    monkeypatch.setattr(am.np, "argmin", lambda a: 0)                     # мутант «первый (нулевой старт)»
    assert not np.array_equal(am.fit_q(V, q, 1e-3, c, m, maxiter=2), out[k].x)


def test_fit_is_deterministic():
    D, V, q = make_view(150, seed=22, theta6=[0.4, 0.6, 0.1, -0.1, -0.3, 0.2])
    c, m = x0_c_m(V)
    assert np.array_equal(am.fit_q(V, q, 1e-3, c, m), am.fit_q(V, q, 1e-3, c, m))


def tree_hash():
    """sha256 готовых выходов, которых может коснуться проверка (R, CM, RD, C; реестр и CHECKPOINT). Каталог AM и docs/otchety/harj_struct не берём:
    их параллельно пишут авторы других листов."""
    import hashlib
    out = {}
    files = [ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"]
    for sub in ("R", "CM", "RD", "C"):
        files += sorted((ROOT / "data/regen/harj_struct" / sub).glob("*.parquet"))
    for p in files:
        out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


@pytest.mark.skipif(am.__file__ is None or "am_model_mut" in getattr(am, "__name__", ""), reason="CLI боевого модуля")
@pytest.mark.parametrize("flag", ["--check-grad"])
def test_check_cli_reads_only_and_exits_zero(flag):
    """AM-M8: боевой `--check-grad` код 0 и не меняет ни одного файла выходов (размер, mtime) в data/regen/harj_struct, docs/otchety/harj_struct, harj_x1."""
    before = tree_hash()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.am_model", flag], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-500:]
    assert "ok" in r.stdout.splitlines()[-1]
    assert tree_hash() == before


def test_check_without_flag_refuses():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.am_model"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
