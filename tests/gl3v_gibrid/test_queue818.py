import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue818 as r

NAMES=list(range(17))
CUT=np.datetime64('2015-04-01')


def batch(n=9):
    s=np.full(17,np.datetime64('2015-01-21'))
    i=np.arange(17)
    y=np.where(i<n,4.,1.)
    return (s,s+1,i,y,np.ones(17),np.full(17,1.5),i/17)


def test_ties():
    x=np.ones(6)
    t=np.array([1.,1.,1.5,1.5,1.5,np.nextafter(1.,2.)])
    y=np.array([2.,3.,2.,3.,4.,np.nextafter(2.,3.)])
    wide,masks,parts=r.parts(y,x,t)
    assert np.array_equal(masks[1],[0,0,0,1,0,1])
    assert np.array_equal(masks[2],[0,1,0,0,1,0])
    np.testing.assert_array_equal(parts['severity'],[0.,1.,0.,0.,1.,0.])
    assert parts['excess2'][4]==2.
    for scale in (.5,1.,2.):
        w,m,p=r.parts(y*scale,t*scale,x*scale)
        np.testing.assert_array_equal(w,wide)
        np.testing.assert_array_equal(m,masks)
        for k in parts:
            np.testing.assert_array_equal(p[k],parts[k])


@pytest.mark.parametrize('n',[1,8,9,17])
def test_exposure(n):
    rows,a=r.analyze([batch(n)],CUT,NAMES,1)
    assert a['eff']==a['share']==1.
    assert a['sync']==(n if n>=9 else 0)
    assert a['names2']==n and a['d2']==1
    assert a['exposure']==pytest.approx(n/3)
    assert a['noHit']==17 and not a['noBand']
    assert sum(t['sync'] for t in rows)==a['sync']
    b=list(batch(n))
    b[5]=b[4].copy()
    _,h=r.analyze([b],CUT,NAMES,1)
    assert h['noBand']==17 and h['noHit']==h['exposure']==0


def test_empty():
    data,h=r.analyze([],CUT,NAMES,0)
    assert len(data)==17 and not any(h.values())


def test_time():
    b=batch()
    with pytest.raises(ValueError):
        r.sample([b],b[1][0])
    with pytest.raises(ValueError):
        r.sample([b,b],CUT)
    with pytest.raises(ValueError):
        r.sample([(b[0],b[1]+100,*b[2:])],CUT+100)
    later=(b[0]+100,b[1]+100,*b[2:])
    def prefix(items):
        return r.analyze([v for v in items if v[1].max()<CUT],CUT,NAMES,1)
    first=prefix([b])
    assert first==prefix([b,later])
    assert first==prefix([b,(*later[:3],later[3]*100,*later[4:])])


def test_support():
    history=[]
    for j in range(60):
        s,v,i,y,x,t,a=batch()
        y=((i+j)%3)*1.5+1+j/1000
        history.append((s+j,v+j,i,y,x,t,a+j/100))
    profiles,h=r.analyze(history,CUT,NAMES,1)
    assert h['Q']==h['R']==h['S']==1
    assert h['eligibleS']==17 and h['d2']==60 and h['sync']==0
    assert h['mass']==pytest.approx(h['base']+h['excess1']+h['excess2'])
    assert all(t['eligibleQ'] for t in profiles)
