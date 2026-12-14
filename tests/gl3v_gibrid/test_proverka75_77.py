"""Known answers for the independent nearest-neighbour audit."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi75_77.py'
spec = importlib.util.spec_from_file_location('audit_neighbours', path)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def frame(ticker, d1, response):
    return pd.DataFrame(dict(ticker=ticker, d1=d1, d5=0., d22=0., B=1., y=response))


def test_boundary_ties_all_included():
    tr = frame(['X']*34, [-1.]*17+[1.]*17, np.arange(1., 35.))
    query = frame(['X'], [0.], [999.])
    np.testing.assert_allclose(a.Neighbours(tr, ['d1'], 75).predict(query), [17.5])


def test_equal_paper_representation_and_fewer_than_eight():
    tr = frame(['A']*20+['B']*2, [0.]*22, [1.]*20+[9.]*2)
    query = frame(['A'], [0.], [999.])
    np.testing.assert_allclose(a.Neighbours(tr, ['d1'], 77).predict(query), [5.])
    np.testing.assert_allclose(a.Neighbours(tr, ['d1'], 76).predict(query), [38/22])


def test_own_paper_and_missing_base():
    tr = frame(['A']*3+['B']*3, [0., 1., 2.]*2, [2.]*3+[8.]*3)
    query = frame(['A', 'B', 'A'], [0., 0., 0.], [0.]*3)
    query.loc[2, 'B'] = np.nan
    result = a.Neighbours(tr, ['d1', 'd5'], 75).predict(query)
    np.testing.assert_allclose(result[:2], [2., 8.])
    assert np.isnan(result[2])


def test_query_response_not_used_and_extra_nan_zero():
    tr = frame(['A']*4, [0., 1., 2., 3.], [1., 2., 3., 4.])
    tr['am'] = [0., np.nan, 0., 0.]
    query = frame(['A'], [.5], [0.]); query['am'] = np.nan
    model = a.Neighbours(tr, ['d1', 'am'], 76)
    first = model.predict(query)
    query['y'] = 1e100
    np.testing.assert_array_equal(model.predict(query), first)
