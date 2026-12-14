"""Known target decompositions for the independent factor audit."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi78_80.py'
spec = importlib.util.spec_from_file_location('audit_factor_tests', path)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def rows():
    p = pd.DataFrame(dict(ticker=['A', 'B'], date=pd.to_datetime(['2015-01-02']*2),
                          tp=pd.to_datetime(['2015-01-05']*2), B=[2., 2.], y=[2., 18.]))
    for column in a.BASE+a.INTRADAY:
        p[column] = [1., 3.]
        p['market_'+column] = 2.
    p['market_down_d1'] = 4.
    p['q'], p['breadth'] = .5, .25
    return p


@pytest.mark.parametrize('name,expected', [('A', 5.), ('B', 5.), ('C', 3.)])
def test_observed_targets_decompose_before_fit(monkeypatch, name, expected):
    monkeypatch.setattr(a.state, 'fit', lambda frame, extra, n: {'rows': frame.copy()})
    p = rows()
    model = a.TwoFactors(p, 78, name)
    np.testing.assert_allclose(model.market['rows'].y, [expected])
    np.testing.assert_allclose(model.individual['rows'].y, np.array([1., 9.])/expected)
    np.testing.assert_array_equal(p.B, [2., 2.])
    assert model.market['rows'].B.eq(1).all()
    assert model.individual['rows'].B.eq(1).all()


def test_feature_centering_and_interactions():
    market, individual = a.equations(rows(), 80)
    np.testing.assert_allclose(individual.d1, [-1., 1.])
    np.testing.assert_allclose(market.d1, [2.])
    np.testing.assert_allclose(individual.down, [1., 3.])
    np.testing.assert_allclose(individual.rel_m, [-2., 2.])
    np.testing.assert_allclose(individual.rel_q, [-.5, .5])
    np.testing.assert_allclose(individual.rel_down, [-1., 3.])
    np.testing.assert_allclose(market.joint, [4.])
