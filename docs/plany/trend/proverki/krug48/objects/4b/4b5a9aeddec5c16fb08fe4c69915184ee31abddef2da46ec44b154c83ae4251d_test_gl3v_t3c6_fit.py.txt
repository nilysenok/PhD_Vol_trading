"""T3, цикл 6: известный ответ gamma-цели, состав 23 признаков, спецификации ступеней, цель T22, отказы (с мутациями)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import c2core, core, eng
from models_v2.gl3v.t3c6 import fit, run


def _toy(n=1500, sigma=1.0, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2014-01-01", periods=n)
    pr = pd.DataFrame({"date": d, "tp": d + pd.Timedelta(days=1), "ticker": "X", "y": np.exp(rng.normal(0.0, sigma, n))})
    return pr, np.ones((n, 1))


def _spec():
    return eng.mk(split="P", esy=1, ntrees=[20], hp={"num_leaves": 4, "min_child_samples": 20, "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0})


def _level(gamma: bool) -> float:
    pr, X = _toy()
    y = pr["y"].to_numpy()
    ytr = np.maximum(y, fit.EPS) if gamma else np.log(y + fit.EPS)
    Y = int(pr["date"].dt.year.max())
    out = fit.fit_noes(pr, X, ytr, Y, _spec(), 42, 22, gamma=gamma)["test"]["f"].to_numpy()
    return float(out.mean())


def test_gamma_level_is_arithmetic_mean_and_l2_is_geometric():
    """Известный ответ: без сигнала gamma-цель даёт среднее (≈ e^0,5 для логнормали σ = 1), L2 на ln — геометрическое (≈ 1)."""
    g, l2 = _level(True), _level(False)
    assert 1.3 < g < 2.1, g
    assert 0.8 < l2 < 1.25, l2
    assert g / l2 > 1.3  # мутация «флаг gamma проигнорирован» даёт отношение 1


def test_own_idx_selects_exactly_23_and_refuses_otherwise():
    cols = data.feature_names("diss")
    assert len(fit.own_idx(cols)) == 23
    assert len(fit.own_idx(data.feature_names("pit_v3"))) == 23
    with pytest.raises(AssertionError):
        fit.own_idx([c for c in cols if c != "rskew"])


def test_leaf_specs():
    a, b = fit.spec_of("H1a", "dev"), fit.spec_of("H1b", "dev")
    assert max(e["num_leaves"] for e in a["hp_by_year"].values()) == 72  # H1a — как база
    assert all(e["num_leaves"] <= 8 for e in b["hp_by_year"].values())
    base, half = fit.f5.spec_of("U5", "dev"), fit.spec_of("U5s", "dev")
    nl = int(core.load_params(5)["num_leaves"])
    for k, e in base["hp_by_year"].items():
        assert half["hp_by_year"][k]["num_leaves"] == max(4, round(int(e.get("num_leaves", nl)) / 2))
    assert fit.spec_of("T22", "dev") == fit.spec_of("A22", "dev") == fit.f3.noes_spec()


def test_t22_target_is_mean_of_next_22_sessions_and_closed_by_tp():
    """Метка T22 = ln(среднее RV за [t+1, t+22]); заканчивается в t⁺ (очистка по t⁺ не нарушена). Мутация: окно [t, t+21] даёт другое число."""
    pr, X, y, off, valid, cols = c2core.matrix2(22, "mix_med", "ln", "dev")
    i = pr.index[(pr["ticker"] == "SBER")][100]
    t, tp = pr.loc[i, "date"], pr.loc[i, "tp"]
    s = pr[pr["ticker"] == "SBER"]
    pan = data.load("dev", "mix")
    rv = pan[pan["ticker"] == "SBER"].set_index("date")["rv"]
    w = rv[(rv.index > t) & (rv.index <= tp)]
    assert len(w) == 22 and s.shape[0] > 0
    assert np.isclose(pr.loc[i, "yc22"], w.mean())
    wrong = rv[(rv.index >= t) & (rv.index < tp)]
    assert not np.isclose(pr.loc[i, "yc22"], wrong.mean())


def test_report_cli_refuses_unknown_and_check_writes_nothing():
    from models_v2.gl3v.t3c6 import report
    p = report.PATH["dev"]
    before = p.read_bytes()
    assert report.main(["--chek", "dev"]) == 2 and report.main(["--check", "x"]) == 2
    assert report.main(["--check", "dev"]) == 0 and p.read_bytes() == before


def test_refusals():
    with pytest.raises(SystemExit):
        fit.registered("T3c6.NOPE", 22, "x")
    with pytest.raises(SystemExit):
        fit._check_steps("dev", ("ZZ",))
    assert run.main(["bogus"]) == 2
