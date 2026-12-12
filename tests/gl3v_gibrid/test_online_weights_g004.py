"""Property checks on artificial queries independent of evaluation data."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid.krug60_62_core import predict


@pytest.mark.parametrize('round_n', [60, 61, 62])
@pytest.mark.parametrize('window', [5, 22, 63])
def test_each_query_matches_its_own_mature_prefix(round_n, window):
    rng = np.random.default_rng(591)
    names = [f'f{i}' for i in range(58)]
    query = pd.DataFrame(rng.lognormal(size=(120, 58)), columns=names)
    query['ticker'] = 'SYNTHETIC'
    query['date'] = pd.date_range('2014-01-01', periods=len(query))
    query[names[22:44]] = 1.
    history = query.assign(tp=query.date+pd.Timedelta(days=22), rv=rng.lognormal(size=len(query)))
    history = history.sample(frac=1, random_state=591)
    sample = query.iloc[[119, 0, 110, 22, 23, 45, 80]]
    f, info, w = predict(sample, history, names, window, round_n, return_weights=True)
    np.testing.assert_allclose(w.sum(axis=1), 1)
    assert np.isfinite(w).all() and (w >= 0).all()
    for i, (_, row) in enumerate(sample.iterrows()):
        mature = history[history.tp < row.date].sort_values('tp').tail(window)
        single = sample[sample.date.eq(row.date)]
        expected, _, weights = predict(single, mature, names, window, round_n, return_weights=True)
        assert info['history_count'][i] == len(mature)
        np.testing.assert_allclose(f[i], expected[0], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(w[i], weights[0], atol=1e-12, rtol=1e-12)
        if not len(mature):
            np.testing.assert_allclose(w[i], 1/58)
        if round_n == 62:
            np.testing.assert_allclose(w[i, 22:44], w[i, 22])
