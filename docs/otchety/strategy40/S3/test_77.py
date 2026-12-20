import numpy as np
from test_series import example
from check_extra import compare
import rules77


def test_lag_and_missing():
    n = 190
    data = example(n)
    market = 500 + np.random.default_rng(411).normal(size=n).cumsum()
    valid = np.ones(n,bool)
    valid[50] = False
    data = (*data,np.zeros(9*n),market,valid)
    f = compare(77,data)
    prefix = [v[:-180] if len(v)>n else v[:-20] for v in data]
    for k,v in compare(77,prefix).items():
        np.testing.assert_array_equal(f[k][:-180],v)
    market[:75] = 100
    a = rules77.signals(*data)
    assert a['B'][0][0]//9>84
    assert not np.any(a['A'][0]//9==50)
