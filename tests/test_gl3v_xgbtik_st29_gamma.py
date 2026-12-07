"""st29 (К9-Л2), связь q: xgboost 2.1.4 `reg:gamma` с base_margin работает в шкале логарифма. Известные ответы на синтетике: при нуле деревьев margin = base_margin (до float32, в котором xgboost хранит
base_margin; 1e-12 недостижимо), ответ predict = exp(margin), число деревьев n — iteration_range, base_score при заданном base_margin не влияет; без шума деревья находят постоянную поправку."""
from __future__ import annotations

import numpy as np
import pytest
import xgboost as xgb

from models_v2.gl3v.xgbtik import st29_cell as C

POINT = {"max_depth": 3, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1.0, "reg_alpha": 0.0, "reg_lambda": 0.0}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3)).astype(np.float32)
    bm = rng.normal(-8.0, 0.7, size=400)
    return X, bm, np.exp(bm + 0.7)


def dm(X, bm, rv):
    return xgb.DMatrix(X, label=rv, base_margin=bm)


def test_zero_trees_margin_is_base_margin(data):
    X, bm, rv = data
    b = C.train(POINT, dm(X, bm, rv), 0, 1, "q")
    m = C.margin(b, dm(X, bm, rv))
    np.testing.assert_array_equal(m, bm.astype(np.float32).astype(np.float64))  # побитно до float32 базового приближения
    assert np.abs(m - bm).max() < 1e-6
    np.testing.assert_allclose(b.predict(dm(X, bm, rv)), np.exp(bm), rtol=1e-5)  # предсказание = опора = exp(base_margin)


def test_prediction_is_exp_of_margin_and_n_trees_is_iteration_range(data):
    X, bm, rv = data
    d = dm(X, bm, rv)
    b = C.train(POINT, d, 20, 1, "q")
    np.testing.assert_allclose(b.predict(d), np.exp(C.margin(b, d)), rtol=1e-6)
    np.testing.assert_allclose(C.margin(b, d, 0 + 1), b.predict(d, output_margin=True, iteration_range=(0, 1)))
    assert not np.allclose(C.margin(b, d, 1), C.margin(b, d, 20))
    assert np.abs(C.margin(b, d, 1) - bm).max() > 0  # деревья сдвигают margin от опоры


def test_base_score_does_not_matter_when_base_margin_given(data):
    X, bm, rv = data
    d = dm(X, bm, rv)
    a = C.margin(xgb.train({"objective": "reg:gamma", "base_score": 0.0, "max_depth": 3, "nthread": 1, "seed": 1}, d, 10), d)
    b = C.margin(xgb.train({"objective": "reg:gamma", "base_score": 1.0, "max_depth": 3, "nthread": 1, "seed": 1}, d, 10), d)
    np.testing.assert_array_equal(a, b)


def test_noise_free_gamma_trees_find_constant_log_shift(data):
    X, bm, rv = data
    d = dm(X, bm, rv)
    m = C.margin(C.train(POINT, d, 150, 1, "q"), d)
    assert np.abs(m - bm - 0.7).max() < 0.02  # RV = опора · e^0,7 ⇒ деревья дают +0,7 в шкале логарифма


def test_gamma_refuses_nonpositive_label(data):
    X, bm, rv = data
    rv = rv.copy()
    rv[0] = 0.0
    with pytest.raises(xgb.core.XGBoostError, match="positive"):
        C.train(POINT, dm(X, bm, rv), 2, 1, "q")


def test_squarederror_link_c_is_identity_scale(data):
    X, bm, rv = data
    d = xgb.DMatrix(X, label=np.log(rv), base_margin=bm)
    b = C.train(POINT, d, 5, 1, "c")
    np.testing.assert_array_equal(b.predict(d), C.margin(b, d))  # у квадрата ошибки ответ = margin (ln RV)
