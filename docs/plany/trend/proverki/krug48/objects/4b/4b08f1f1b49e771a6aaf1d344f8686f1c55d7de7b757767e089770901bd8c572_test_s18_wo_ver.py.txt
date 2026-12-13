"""W4-O, независимая проверка (стадия 2): тождества п. 4-5, штраф, контроль O1c без переноса, общий пул трёх обучаемых рядов, оракул.
Формулы записаны заново (не через wo_model); Y — синтетическая, реальная RV не читается."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import wo_data as OD
from models_v2.s18 import wo_walk as WW

ROOT = Path(__file__).resolve().parents[1]


def ql(y, f):
    return y / f - np.log(y / f) - 1.0


@pytest.fixture(scope="module")
def D():
    return OD.load()


def test_identities_p4_p5_and_penalty_own_formulas(D):
    fa, fk = D["fa"], D["fk"]
    rng = np.random.default_rng(101)
    y = fa * np.exp(rng.normal(-0.05, 0.4, len(fa)))
    a = rng.random(len(fa))
    h = np.log(fk / fa)
    F = fa * np.exp(a * h)
    delta = a * h + (y / fa) * (np.exp(-a * h) - 1.0)
    assert np.max(np.abs(ql(y, F) - ql(y, fa) - delta)) < 1e-12
    lhs = 0.5 * (ql(y, fa) + ql(y, fk)) - ql(y, np.sqrt(fa * fk))
    rhs = y / 2 * (1 / np.sqrt(fa) - 1 / np.sqrt(fk)) ** 2
    assert np.max(np.abs(lhs - rhs) / np.maximum(1, np.abs(rhs))) < 1e-12
    g = np.log(F / fa)
    assert np.max(np.abs(g + np.exp(-g) - 1.0 - ql(fa, F))) < 1e-12
    assert (lhs >= -1e-15).all()                      # выпуклость: 50/50 не хуже среднего двух каналов


def test_identity_mutants_are_not_silent(D):
    fa, fk = D["fa"], D["fk"]
    y = fa * 1.3
    rhs = y / 2 * (1 / np.sqrt(fa) - 1 / np.sqrt(fk)) ** 2
    lhs = 0.5 * (ql(y, fa) + ql(y, fk)) - ql(y, np.sqrt(fa * fk))
    assert np.max(np.abs(lhs - (y / 2 * (1 / fa - 1 / fk) ** 2))) > 1e-6        # перепутанный корень
    assert np.max(np.abs(lhs - rhs)) < 1e-12


def test_control_is_plain_shift_no_wrap_no_fill(D):
    X, Xc = D["X"], D["Xc"]
    ref = pd.DataFrame(X).shift(252).to_numpy()       # pandas: NaN в первых 252, без переноса и заполнения
    assert np.array_equal(Xc, ref, equal_nan=True)
    assert np.isnan(Xc[:252]).all()
    hole = np.flatnonzero(np.isnan(X[:, 2]) & (np.arange(len(X)) > 649))[0]       # дыра маски 2022-04-29 не заполнена
    assert np.isnan(Xc[hole + 252, 2]) and np.isfinite(Xc[hole + 252, :2]).all()
    assert not np.array_equal(Xc[300:900], X[300:900], equal_nan=True)


def test_one_pool_for_three_learned_series_and_control_differs(D):
    rng = np.random.default_rng(5)
    y = np.sqrt(D["fa"] * D["fk"]) * np.exp(rng.normal(-0.045, 0.3, len(D["fa"])))
    W = {v: WW.walk(D, y, v) for v in ("wo1", "wo1b", "wo1c")}
    for v in ("wo1b", "wo1c"):
        assert np.array_equal(W[v]["n_pool"], W["wo1"]["n_pool"])
        assert np.array_equal(W[v]["refit_D"], W["wo1"]["refit_D"])
    assert (W["wo1"]["code"] == "hist").mean() > 0.6
    live = W["wo1"]["code"] == "fit"
    assert live.any() and not np.array_equal(W["wo1"]["alpha"][live], W["wo1c"]["alpha"][live])


def test_no_best_channel_oracle_in_code_or_pool():
    for f in ("wo_model", "wo_walk", "wo_diag", "wo_data"):
        src = (ROOT / ("models_v2/s18/%s.py" % f)).read_text(encoding="utf-8")
        names = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
        assert not {n for n in names if "oracle" in n.lower() or "winner" in n.lower() or "label" in n.lower()}, f
    mod = (ROOT / "models_v2/s18/wo_model.py").read_text(encoding="utf-8")
    assert "< 0" not in mod.replace("<= 0", "")        # нет метки «K выиграл» в обучении
