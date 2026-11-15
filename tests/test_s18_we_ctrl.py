"""W1-E, независимая проверка (стадия 2): контроль E1b (поворот неожиданностей внутри дня) и PIT ортогонализации/медианы.
Известный ответ на синтетике + мутации на копиях `we_data.py` (каталог — `W1_MUT_DIR` или tmp_path); подмены не остаются в `sys.modules`.
Тесты не читают боевые данные и ничего не пишут в боевые каталоги."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import we_data as WD

SRC = Path(WD.__file__)
NS, P, N = WD.NS, 14, 30


def _load(old: str | None, new: str | None, d: Path, name: str):
    text = SRC.read_text()
    if old is not None:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    f = d / (name + ".py")
    f.write_text(text)
    spec = importlib.util.spec_from_file_location("we_mut_" + name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # не регистрируем в sys.modules (№ 43/52/110)
    return mod


@pytest.fixture
def mdir(tmp_path):
    return Path(os.environ["W1_MUT_DIR"]) if os.environ.get("W1_MUT_DIR") else tmp_path


def _world(seed=0, rho=0.5):
    """a_{i,k,d} = общий белый по слотам фактор дня + идиосинкразия; истинная корреляция пары = rho."""
    r = np.random.default_rng(seed)
    com = r.normal(size=(N, 1, NS))
    A = np.sqrt(rho) * com + np.sqrt(1 - rho) * r.normal(size=(N, P, NS))
    days = pd.bdate_range("2020-01-01", periods=N)
    return A, days


def _rho(mod, A):
    return float(np.nanmean(mod.mean_corr(A)[0]))


def test_known_answer_rho_and_control_destroys_synchrony():
    A, days = _world()
    assert _rho(WD, A) == pytest.approx(0.5, abs=0.04)
    assert abs(_rho(WD, WD.rotate(A, days))) < 0.05


def test_control_keeps_marginals_bitwise_and_k_range():
    A, days = _world(1)
    A[:, 3, 5:9] = np.nan
    R = WD.rotate(A, days)
    for i in range(P):
        assert np.array_equal(np.sort(A[:, i], axis=1), np.sort(R[:, i], axis=1), equal_nan=True)
    for i in (0, 5, 13):
        k = WD.rot_offsets(days, i)
        assert k.min() >= 6 and k.max() <= 46
        assert np.array_equal(k[:10], WD.rot_offsets(days[:10], i))  # k зависит только от (i, d)
    assert not np.array_equal(A, R)


@pytest.mark.parametrize("name,old,new", [
    ("k_zero", "ORTHO_W, ORTHO_MIN, CLIP, U1_TOL, K_LO, K_HI = 252, 200, 4.0, 1.1, 6, 46", "ORTHO_W, ORTHO_MIN, CLIP, U1_TOL, K_LO, K_HI = 252, 200, 4.0, 1.1, 0, 0"),
    ("same_k_all_stocks", "np.array([np.random.default_rng([0, i, d.toordinal()])", "np.array([np.random.default_rng([0, 0, d.toordinal()])"),
])
def test_mutation_control_keeps_synchrony_caught(mdir, name, old, new):
    A, days = _world()
    m = _load(old, new, mdir, "we_" + name)
    assert abs(_rho(m, m.rotate(A, days))) > 0.3          # мутант не разрушает синхронность
    assert abs(_rho(WD, WD.rotate(A, days))) < 0.05       # честный — разрушает (тест падал бы на мутанте)


def test_mutation_cross_day_roll_breaks_marginals_caught(mdir):
    A, days = _world(2)
    m = _load("out[:, i] = np.take_along_axis(A[:, i], idx, axis=1)", "out[:, i] = np.roll(A[:, i].ravel(), 7).reshape(A[:, i].shape)", mdir, "we_roll")
    R = m.rotate(A, days)
    same = all(np.array_equal(np.sort(A[:, i], axis=1), np.sort(R[:, i], axis=1)) for i in range(P))
    assert not same  # мутант переносит бары между днями — маргиналы акции-дня нарушены


def _ortho_inputs(seed=3, n=320):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 4))
    rho = 0.1 + X @ np.array([0.05, 0.02, 0.03, 0.01]) + 0.02 * r.normal(size=n)
    return rho, X


def _ref_s(rho, X, t):
    """Независимый эталон: МНК по 252 прошлым сессиям (без t), s = clip(e/σ̂, ±4), σ̂ с ddof = 5."""
    w = np.arange(t - 252, t)
    Z = np.column_stack([np.ones(len(rho)), X])
    b = np.linalg.lstsq(Z[w], rho[w], rcond=None)[0]
    res = rho[w] - Z[w] @ b
    return float(np.clip((rho[t] - Z[t] @ b) / np.sqrt(res @ res / (len(w) - 5)), -4, 4))


def test_ortho_pit_future_does_not_change_past_and_current_day_not_in_fit():
    rho, X = _ortho_inputs()
    s0, _ = WD.ortho(rho, X)
    t = 280
    r2 = rho.copy()
    r2[t + 1:] += 5.0
    s1, _ = WD.ortho(r2, X)
    assert np.array_equal(s0[:t + 1], s1[:t + 1], equal_nan=True)
    assert s0[t] == pytest.approx(_ref_s(rho, X, t), abs=1e-9)


@pytest.mark.parametrize("name,new", [("fit_plus1", "np.arange(max(0, t - ORTHO_W), t + 1)"), ("fit_plus2", "np.arange(max(0, t - ORTHO_W), t + 2)")])
def test_mutation_ortho_window_with_current_or_future_caught(mdir, name, new):
    rho, X = _ortho_inputs()
    m = _load("np.arange(max(0, t - ORTHO_W), t)", new, mdir, "we_" + name)
    t = 280
    r2 = rho.copy()
    r2[t + 1:] += 5.0
    try:
        leak_now = abs(m.ortho(rho, X)[0][t] - _ref_s(rho, X, t)) > 1e-9
        leak_future = not np.array_equal(m.ortho(rho, X)[0][:t + 1], m.ortho(r2, X)[0][:t + 1], equal_nan=True)
    except IndexError:  # окно t+2 на последней строке читает за концом ряда — тоже заглядывание вперёд
        leak_now = leak_future = True
    assert leak_now or leak_future


def test_past_median_excludes_current_day_and_mutation_caught(mdir):
    r = np.random.default_rng(4)
    X, seg = r.normal(size=(60, 3)), np.zeros(60, int)
    t = 40
    X2 = X.copy()
    X2[t] += 50.0
    assert np.array_equal(WD.past_median(X, seg)[t], WD.past_median(X2, seg)[t])
    m = _load(".shift(1).rolling(MED_W", ".shift(0).rolling(MED_W", mdir, "we_med")
    assert not np.array_equal(m.past_median(X, seg)[t], m.past_median(X2, seg)[t])
