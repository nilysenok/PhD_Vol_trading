import numpy as np
from test_series import example
from extra import parts
from check_extra import compare
import rules76


def test_split():
    data = example(140)
    pay = np.zeros(len(data[0]))
    pay[9*6] = 4.
    inputs = (*data,pay)
    r = rules76.signals(*inputs)
    assert r['A'][0][0]==98 and r['A2'][0][0]==107
    f = compare(76,inputs)
    for k,v in compare(76,[x[:-360] for x in inputs]).items():
        np.testing.assert_array_equal(v,f[k][:-360])


def test_sale():
    price = np.ones((18,1))*10
    price[9:] = 11
    held = np.arange(18)[:,None]<9
    n,i = parts({'o':price,'c':price},held)
    assert n[1]==np.log(1.1)/3 and not i.any()
