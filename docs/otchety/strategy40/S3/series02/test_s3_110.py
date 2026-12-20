from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))


def compare(t,p,k,right=None):
    import rules110,peer110
    inputs = t,t,p,p,p,p,k,np.ones_like(k) if right is None else right
    first,second = (m.signals(*inputs) for m in (rules110,peer110))
    assert set(first)==set(second)==set('ABCH')
    for key in first:
        np.testing.assert_array_equal(first[key],second[key])
    return first


def test_extending():
    t = np.arange(60)
    p = 10+t
    p[2:6] = [14,12,16,14]
    x = compare(t,p,t<20)
    assert all(v[37] and not v[38] for v in x.values())
    p[22] = 19
    x = compare(t,p,t<20)
    assert not x['B'][22:].any() and x['C'][22] and x['A'][22]
    p[23] = 10
    x = compare(t,p,t<20,t!=24)
    assert not x['A'][23:].any() and not x['C'][23:].any()
    assert x['H'][23] and not x['H'][24:].any()
    assert not compare(t,p,t<20,t!=19)['H'][20]


def test_no_lookahead():
    rng = np.random.default_rng(42)
    t = np.delete(np.arange(460),[10,20,30])
    p = rng.random(len(t))
    k = rng.random(len(t))>.09
    x = compare(t,p,k)
    for i in [3,20,100,201,450]:
        for name,value in compare(t[:i],p[:i],k[:i]).items():
            np.testing.assert_array_equal(value,x[name][:i])
    assert not compare(t,10+t,t<21)['B'][t==21]
    assert not compare(np.arange(6),np.array([1,4,3,6,2,7]),np.arange(6)<4)['C'][4]


def test_bootstrap_and_order():
    import s3stage as s
    import s3audit as a
    rng = np.random.default_rng(25)
    monthly = [(rng.normal(size=n),rng.random(n)>.4) for n in (48,36)]
    cover = {k:dict(series=x,affected=y) for k,(x,y) in zip(('h1','h2'),monthly)}
    with patch.object(s.r.stats70,'_bootstrap_limits',s.limits):
        assert s.r.stats70._bootstrap(cover)==a.bootstrap(monthly)
    assert s.limits(np.arange(10000.)[::-1])['q3']==2
    with pytest.raises(Exception,match='round order'):
        s.freeze(150)
