from pathlib import Path
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def folders(monkeypatch):
    folder = Path(__file__).parent
    for p in (folder.parent.parent,folder.parent,folder):
        monkeypatch.syspath_prepend(str(p))
    import s3remedy


def compare(g,n):
    import importlib
    modules = [importlib.import_module(f'{prefix}{n}') for prefix in ('rules','peer')]
    a,b = modules
    if hasattr(a,'features'):
        g.update(a.features(g))
        for k,v in b.features(g).items():
            np.testing.assert_array_equal(g[k],v)
    ans = {}
    for key,target in a.plan(g).items():
        np.testing.assert_array_equal(target,b.plan(g)[key])
        for delays in ((1,2),(2,1),(2,2),(1,1)):
            x,w = a.execute(g,key,delays,target)
            y,v = b.execute(g,key,delays,target)
            for field in x:
                np.testing.assert_array_equal(x[field],y[field],err_msg=field+' '+key)
            np.testing.assert_array_equal(w,v)
            np.testing.assert_array_equal(w>0,x['fills'].cumsum(0))
            assert w.sum(1).max()<=3 and not (w[1:]>w[:-1])[~g['right'][1:]].any()
            ans[key] = x
    return ans


def sliced(g,size):
    return {k:v[:size].copy() for k,v in g.items()}


def prefix(g,n,size):
    x = compare(sliced(g,size),n)
    y = compare(g,n)
    for k in x:
        for field in x[k]:
            np.testing.assert_array_equal(x[k][field],y[k][field][:size])
    return y


def test_lagged_exchange():
    from test_s3_126 import tape
    g = tape(108)
    g['right'][27:54,0] = False
    g['right'][27:54,3] = True
    g['k'] = g['right'].copy()
    g['h'] = g['c']+.1
    x = prefix(g,1,63)
    assert x['A']['events'][63,2]==1
    assert x['A']['held'][56,0]
    g['o'][54,3] *= 2
    z = compare(g,1)
    np.testing.assert_array_equal(z['A']['held'][:63,0],x['A']['held'][:63,0])
    assert z['A']['events'][63,2]==0


def test_scarcity():
    from test_s3_142 import scenario
    g = scenario()
    g['h'] = g['c']+.1
    x = prefix(g,1,36)
    assert x['B']['events'][29,0,3]
    assert x['C']['events'][27,0,1]
    g['c'][27:36,3] *= 2
    g['k'][34:36,3] = False
    y = compare(g,1)
    np.testing.assert_array_equal(x['C']['held'][:36,1],y['C']['held'][:36,1])
    import rules1,peer1
    for t in range(27,36):
        assert rules1.rank(g,t,1)==peer1.position(g,t,1)==rules1.rank(g,27,1)


def test_current_day_cut_148():
    from test_s3_148 import data
    from dated148 import schedule
    g = data()
    x = schedule(148,g)
    for i in [10,11,12,16,19,20,50,51,60]:
        z = sliced(g,i+1)
        for key in ('hh','c','fresh','passed','k'):
            z[key][i:] = False
        y = schedule(148,z)
        for a,b in zip(x,y):
            for key,arr in a.items():
                np.testing.assert_array_equal(arr[:i+1],b[key])
