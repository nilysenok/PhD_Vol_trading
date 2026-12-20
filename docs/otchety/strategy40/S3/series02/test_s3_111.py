from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))


def compare(g,key,delay):
    from repeat111 import rules111,peer111,s
    np.testing.assert_array_equal(rules111.model(g,key),peer111.model(g,key))
    with patch.object(s.r.author70,'_Queue',rules111.queue(g,key)), \
         patch.object(s.r.peer70,'PositionQueue',peer111.queue(g,key)):
        args = g['o'],g['k'],g['right'],g['month'],*delay
        x,y = (m.execute(*args) for m in (s.r.author70,s.r.peer70))
        for field in ('held','orders','fills'):
            np.testing.assert_array_equal(x[field],y[field])
    return x


def test_reentry():
    t = np.arange(90)[:,None]
    p = 100-t.astype(float)
    g = dict(o=p,h=p+1,l=p-1,c=p,k=(t<18)|(t>=22),right=t>=0,month=t[:,0]//45)
    for k in 'ABCH':
        x = compare(g,k,(1,1))
        assert np.where(x['orders'][:,0]>0)[0].tolist()==[0,45]
        p[30] = 110
        y = compare(g,k,(2,2))
        if k in 'AB':
            assert y['orders'][30,0]==1
        p[30] = 70
    g.update(k=(t<50)|(t>=55),month=np.zeros(90))
    assert compare(g,'C',(1,1))['orders'][55,0]==1


def test_missing():
    rng = np.random.default_rng(42)
    p = rng.random((540,4))+100
    p[rng.random(p.shape)<.05] = np.nan
    rights = np.repeat(rng.random((6,4))>.2,90,axis=0)
    k = rng.random(p.shape)>.2
    for i in range(1,len(k)):
        k[i,np.isnan(p[i])] = k[i-1,np.isnan(p[i])]
    g = dict(o=p,h=p+1,l=p-1,c=p,k=k,right=rights,month=np.arange(540)//90)
    for key in 'ABCH':
        for delays in [(1,2),(2,1)]:
            compare(g,key,delays)
