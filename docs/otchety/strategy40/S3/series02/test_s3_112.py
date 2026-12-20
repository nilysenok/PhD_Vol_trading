from pathlib import Path
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))


def test_history():
    from s3hold import signals
    rng = np.random.default_rng(42)
    p = rng.random((1620,12))+100
    p[rng.random(p.shape)<.01] = np.nan
    k = rng.random(p.shape)>.13
    for i in range(1,len(k)):
        k[i,np.isnan(p[i])] = k[i-1,np.isnan(p[i])] if i else False
    right = np.repeat(rng.random((10,12))>.05,162,axis=0)
    g = dict(o=p,c=p,k=k,right=right,month=np.arange(1620)//162)
    x = signals(g,112)
    for key in 'ABCH':
        assert np.any(x[key]!=k)
    part = signals({key:v[:1440] for key,v in g.items()},112)
    for name in part:
        np.testing.assert_array_equal(part[name],x[name][:1440])


def test_cancel_before_stress_fill():
    from s3hold import s,queues,signals
    p = 100+np.arange(45)[:,None]
    g = dict(o=p,c=p,k=p==109,right=p>0,month=np.zeros(45))
    x = signals(g,112)
    assert x['A'][11] and x['H'][25] and not x['H'][26]
    one,two = queues(g)
    with one,two:
        for m in (s.r.author70,s.r.peer70):
            y = m.execute(p,x['A'],g['right'],g['month'],2,2)
            assert not y['fills'].any() and y['orders'].sum()==1
