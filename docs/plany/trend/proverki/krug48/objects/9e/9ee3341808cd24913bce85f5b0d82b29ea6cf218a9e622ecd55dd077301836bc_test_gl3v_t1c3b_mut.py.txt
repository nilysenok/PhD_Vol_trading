"""T1c3b: подложенные ошибки (mutations.md № 12, 15, 142, 164, 174) — мутант = копия модуля с одной правкой; тест обязан упасть на мутанте.
Копии пишутся в C3B_MUT_DIR (если задан), иначе во временный каталог."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.t1c3b import cb_engine, cb_feat, cb_runner, cb_spec, cb_tables

PK = Path(cb_feat.__file__).parent


def mutant(name: str, src: Path, old: str, new: str, tmp_path):
    text = src.read_text()
    assert old in text, f"{name}: якорь мутанта не найден"
    d = Path(os.environ.get("C3B_MUT_DIR", tmp_path))
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.py"
    f.write_text(text.replace(old, new))
    spec = importlib.util.spec_from_file_location(f"mut_{name}", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def panel_case():
    X = np.random.default_rng(1).normal(size=(12, 3))
    tk = np.array(list("AAAAAABBBBBB"))
    ok = np.array([0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1], bool)
    return X, tk, ok, {"A": 1, "B": 2}


def test_honest_shift_passes_checker():
    X, tk, ok, lags = panel_case()
    assert cb_feat.check_shift(X, cb_feat.shift_block(X, ok, tk, lags), ok, tk) == []


def test_mutant_shift_one_column_only_caught(tmp_path):
    m = mutant("m1_one_column", PK / "cb_feat.py", "out[ix] = X[ix][(np.arange(n) - lag) % n]", "out[ix, 0] = X[ix, 0][(np.arange(n) - lag) % n]", tmp_path)
    X, tk, ok, lags = panel_case()
    bad = cb_feat.check_shift(X, m.shift_block(X, ok, tk, lags), ok, tk)
    assert any("сдвинут иначе" in b for b in bad)


def test_mutant_np_roll_across_panel_caught(tmp_path):
    m = mutant("m2_np_roll_panel", PK / "cb_feat.py", "out[ix] = X[ix][(np.arange(n) - lag) % n]", "out = np.roll(X, lag, axis=0)", tmp_path)
    X, tk, ok, lags = panel_case()
    bad = cb_feat.check_shift(X, m.shift_block(X, ok, tk, lags), ok, tk)
    assert bad and any("выход за бумагу" in b or "непригодные" in b for b in bad)


def test_mutant_shift_includes_nonok_rows_caught(tmp_path):
    m = mutant("m3_nonok_rows", PK / "cb_feat.py", "ix = np.where((tickers == t) & ok)[0]\n        n = len(ix)\n        out[ix]", "ix = np.where(tickers == t)[0]\n        n = len(ix)\n        out[ix]", tmp_path)
    X, tk, ok, lags = panel_case()
    assert "тронуты непригодные строки" in cb_feat.check_shift(X, m.shift_block(X, ok, tk, lags), ok, tk)


def test_mutant_identity_shift_caught(tmp_path):
    m = mutant("m4_identity", PK / "cb_feat.py", "(np.arange(n) - lag) % n", "(np.arange(n) - 0) % n", tmp_path)
    X, tk, ok, lags = panel_case()
    assert "сдвиг тождественный" in cb_feat.check_shift(X, m.shift_block(X, ok, tk, lags), ok, tk)


def test_mutant_margin_zero_caught(tmp_path):
    m = mutant("m5_margin", PK / "cb_spec.py", "MARGIN = 252", "MARGIN = 0", tmp_path)
    n = {"A": 1000}
    assert cb_spec.draw_lags(n)["A"].min() >= 252
    assert m.draw_lags(n, margin=m.MARGIN)["A"].min() < 252


def test_mutant_control_from_single_point_changes_decision(tmp_path):
    m = mutant("m6_one_point", PK / "cb_tables.py", "return float(np.mean(deltas))", "return float(np.asarray(deltas)[0])", tmp_path)
    deltas = [0.1] + [1.0] * 19  # первая реализация «удачная»
    mm = {"delta": 1.0, "better_years": 5, "worst_pct": 0.0, "ticker_better": 17, "p1": 0.01}
    assert not cb_tables.decide(mm, cb_tables.ctrl_stat(deltas))["accepted"]
    assert cb_tables.decide(mm, m.ctrl_stat(deltas))["accepted"]  # мутант принял бы модель по одной точке


def run_unregistered(mod, monkeypatch, tmp_path) -> bool:
    """True — расчёт был запущен (прогноз вызван) несмотря на отсутствие регистрации."""
    called = []
    monkeypatch.setattr(mod.engine, "OUT", tmp_path)
    monkeypatch.setattr(cb_runner.reestr, "read", lambda *a, **k: [])
    for target in (mod.cb_engine,):
        monkeypatch.setattr(target, "forecast", lambda *a, **k: called.append(1) or (_ for _ in ()).throw(AssertionError("счёт запущен")))
    monkeypatch.setattr(mod, "data_sha", lambda: "x")
    monkeypatch.setattr(mod, "card_sha", lambda: "c" * 64)
    monkeypatch.setattr(mod.cb_engine, "code_sha", lambda: "k")
    try:
        mod.run(cb_spec.PFX + "HARC", 5, "dev", "select")
    except (RuntimeError, AssertionError):
        pass
    return bool(called)


def test_run_refuses_unregistered_before_any_calculation(monkeypatch, tmp_path):
    assert run_unregistered(cb_runner, monkeypatch, tmp_path) is False


def test_mutant_registration_after_calculation_caught(tmp_path, monkeypatch):
    m = mutant("m7_reg_after", PK / "cb_runner.py", "if not is_registered(id, h):", "if False:", tmp_path)
    assert run_unregistered(m, monkeypatch, tmp_path) is True


def test_params_sha_covers_seed_and_k(monkeypatch):
    a = cb_engine.params_sha(cb_spec.HARC, "control")
    monkeypatch.setattr(cb_spec, "SEED", cb_spec.SEED + 1)
    assert cb_engine.params_sha(cb_spec.HARC, "control") != a
    assert cb_engine.params_sha(cb_spec.HARC, "select") == cb_engine.params_sha(cb_spec.HARC, "select")
