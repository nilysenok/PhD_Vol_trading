import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid.krug58_59 import bounds, minorants


def losses(x):
    return 1/x + np.log(x) - 1


def means(r, w):
    return {'A': (r*w).sum(axis=1), 'G': np.exp((np.log(r)*w).sum(axis=1)), 'H': 1/(w/r).sum(axis=1)}


def test_lower_bound_at_simplex_vertices_and_inside():
    rng = np.random.default_rng(515)
    r = np.exp(rng.normal(size=(500, 58)))
    for w in [np.eye(58)[0], rng.dirichlet(np.ones(58))]:
        for k, lower in minorants(r):
            assert ((lower*w).sum(axis=1) <= losses(means(r, w)[k]) + 1e-12).all()


@pytest.mark.parametrize('n', [58, 59])
def test_equal_paper_weights_with_missing_dates(n):
    rng = np.random.default_rng(13)
    p = pd.MultiIndex.from_product([range(17), pd.date_range('2019-01-30', periods=8)],
                                   names=['ticker', 'date']).to_frame(index=False).iloc[5:].copy()
    p['rv'] = rng.uniform(.1, 1, len(p))
    r = rng.lognormal(size=(len(p), 58))
    for k, lower, count in bounds(p, p.rv.to_numpy()[:, None]*r, n):
        assert count == (8 if n == 58 else 33)
        actual = losses(means(r, np.ones(58)/58)[k])
        assert 0 <= lower <= p.assign(loss=actual).groupby('ticker').loss.mean().mean()


@pytest.mark.parametrize('n', [58, 59])
def test_identical_pool(n):
    p = pd.DataFrame(dict(ticker=range(17), date=pd.Timestamp('2019-05-01'), rv=1.))
    for _, lower, _ in bounds(p, np.full((17, 58), 2.), n):
        assert lower == pytest.approx(losses(2.))
