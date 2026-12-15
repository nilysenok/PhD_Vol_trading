import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue755 as r


def dt(*args):
    return np.array(args,dtype='datetime64[D]').astype(int)


def test_roll():
    d=dt('2010-12-30','2010-12-31','2011-01-03')
    for k in r.SHIFTS:
        e=r.events(d+k,k)
        np.testing.assert_array_equal(e[:,1],d[1])
        np.testing.assert_array_equal(e[:,2],[1,2,3])


def test_group():
    d=dt('2015-07-02','2015-07-03','2015-07-06','2015-07-08')
    e=r.events(np.tile(d,17),0)
    assert r.counts(e,'L')==dict(bg=1,plus=3,ph=1,minus=0,mh=0)
    assert r.counts(e,'C')==dict(bg=1,plus=2,ph=1,minus=1,mh=1)
    assert r.counts(e,'T')==dict(bg=1,plus=1,ph=1,minus=1,mh=1)
    assert len(np.unique(r.events(np.r_[d,dt('2015-09-07')],0)[:,1]))==3


def test_cut():
    days=[np.arange(15500,15700+i,2) for i in range(17)]
    changed=[np.r_[x[x<15680],np.arange(15680,15890)] for x in days]
    early=[x[x<15680] for x in days]
    result=list(r.measure(days,15600,15679,22,0))
    assert all(v['train']==28 and v['personal']==18 and not v['joint'] for v in result)
    for seq in [changed,early]:
        assert result==list(r.measure(seq,15600,15679,22,0))
    history,now=r.windows(days,15600,15679,22)
    assert history[0][-1]==15598 and now[0][0]==15644 and now[0][-1]==15678
    with pytest.raises(ValueError):
        list(r.measure(days,15600,15643,22,1))


def test_support():
    terms=dict(bg=1,plus=3,ph=2,minus=2,mh=2)
    d=dict(train=22,personal=1,**terms,**{'old'+k:v for k,v in terms.items()})
    assert all(r.eligible(d,form) for form in r.FORMS)
    d['oldmh']=1
    assert r.eligible(d,'L') and not r.eligible(d,'C')
    d['ph']=1
    assert not r.eligible(d,'L')


def test_adjacent_years():
    assert len(r.table(2013,2019))==9*10*3
    old=r.events(dt('2016-12-30','2017-01-02','2017-01-03'),0)
    assert old[0,1]==old[-1,1]==old[1,0]
