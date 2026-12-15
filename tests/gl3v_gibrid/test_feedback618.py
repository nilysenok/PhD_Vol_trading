import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import feedback618 as g, screen618 as run


def fixture():
    rng = np.random.default_rng(618)
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2015-01-02',periods=115).to_numpy('datetime64[D]')
    b = rng.normal(0.,.3,(len(d),17))
    rv = np.exp(rng.normal(size=b.shape))
    rv[1:4,1] = np.nan
    rv[5,3] = 0.
    xp = np.exp(rng.normal(0.,.1,size=b.shape))
    direct = xp*np.exp(b)
    starts = np.isin(np.arange(len(d)),[0,55])
    return names,d,starts,rv,xp,direct


@pytest.mark.parametrize('h',[1,5,22])
def test_distinct_and_time(h):
    names,d,starts,rv,xp,direct = fixture()
    w,n,v = g.issue(names,h,d,starts,rv,xp,direct)
    assert np.all(n[:h+1]==0)
    assert np.all(w[:h+1]==.5)
    assert n[h+1,2]==1 and v[h+1,2]==d[h]
    assert n[h+1,1]==0 and v[h+4,1]==d[h+3]
    assert n[-1,0]==n[-1,2]-int(h<=np.argmax(d==g.BREAK))
    assert n[55,3]==55-h
    assert (w[55,:,1]==w[55,:,2]).all()
    assert (w[55:,:,2]==w[55,:,2]).all()
    prev = g.combine(dict(B=np.ones_like(xp),XP=xp,T=direct),w)
    weights = dict(zip(g.WEIGHTS,np.moveaxis(w,2,0)),XP=0.,T=1.,P=.5)
    for k in g.CHANNELS:
        for j in ('B','XP','T','P','G',k+'K',k+'C','OR','RR','HR'):
            if j!=k+'R':
                assert abs(prev[k+'R']-prev[j]).max()>1.e-7
                if j!='B':
                    assert abs(weights[k+'R']-weights[j]).max()>1.e-7
    changed = rv.copy()
    changed[62:] = 1.e8
    for new in [changed,rv[:62]]:
        short = g.issue(names,h,d[:63],starts[:63],new,xp[:63],direct[:63])
        for a,b in zip(short,(w,n,v)):
            np.testing.assert_array_equal(a,b[:63])
    same = g.issue(names,h,d,starts,rv,xp,xp)[0]
    assert (same==.5).all()
    scaled = g.issue(names,h,d,starts,rv*128,xp*128,direct*128)[0]
    np.testing.assert_array_equal(w,scaled)


def test_current_and_carry():
    names,d,starts,rv,xp,direct = fixture()
    rv[:] = 1.
    xp[:] = direct[:] = 1.
    # An old disagreement loses at a zero target after version change.
    direct[54] = 2.
    rv[59] = 0.
    w,n,v = g.issue(names,5,d,starts,rv,xp,direct)
    assert (w[59]==.5).all()
    assert (w[60,:,1]==0.).all() and (w[60,:,2]==.5).all()
    assert (v[60]==d[59]).all()
    clock = g.Clock(names,5)
    clock.open(d[0],xp[0],direct[0],True)
    with pytest.raises(ValueError):
        clock.open(d[1],xp[1],direct[1],False)
    with pytest.raises(ValueError):
        clock.close(d[1],rv[0])


def test_gradient():
    for b in (-.6,.7):
        for y in (0.,.01,1.,2.,200.):
            p = .35
            def objective(q):
                return y*np.exp(-b*q)+b*q
            r = g.gradient(y,np.exp(b*p),b,p)
            der = (objective(p+1.e-5)-objective(p-1.e-5))/2.e-5
            assert np.isclose(r[0]-r[1],der)
            for a in (0.,.1,.9,1.):
                assert objective(p)-objective(a)<=r[0]*(1.-a)+r[1]*a+1.e-13


def test_branch():
    names,d,starts,rv,xp,direct = fixture()
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    rng = np.random.default_rng(618)
    z = np.exp(rng.normal(size=len(dates)*17))
    frame = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=z,jump=.2*z))
    part = frame.loc[frame.date>='2015-01-01']
    symbols = {}
    shape = (part.date.nunique(),17)
    for h in run.f.H:
        symbols['full',h,'2015'] = dict(B=np.ones(shape),XP=np.exp(rng.normal(size=shape)),
                                        T=np.exp(rng.normal(size=shape)))
    out = defaultdict(list)
    run.branch('full',2015,frame,symbols,out,io.BytesIO(),io.BytesIO())
    assert len(out['ledger'])==42 and len(out['weights'])==510
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    for k in ('ledger','groups'):
        data[k]['block'] = '2016'
    assert len(run.decision(data))==9
    rows = run.timed_support('full',2016,frame)
    assert len(rows)==12 and sum(r['eligible'] for r in rows)>=9
    with pytest.raises(ValueError):
        run.sufficient(rows)


def test_stream():
    from hashlib import sha256
    v = bytes(17*10*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,10)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,10)
