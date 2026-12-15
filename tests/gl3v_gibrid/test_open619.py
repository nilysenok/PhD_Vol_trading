import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import open619 as g, screen619 as run
from models_v2.gl3v.gibrid.revisions596 import trajectory,logmean


def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),'rv'] = 0.
    return names,x,d.to_numpy('datetime64[D]')


def inputs(history,dates,h):
    xp = np.column_stack([np.exp(logmean(u[:,d.searchsorted(dates)],v,h+1))
                          for d,_,u,v in history])
    rng = np.random.default_rng(619+h)
    b = rng.normal(0.,.26,size=xp.shape)
    return dict(B=xp*.94,XP=xp,T=xp*np.exp(b),P=xp*np.exp(.5*b),
                OR=xp*np.exp(rng.random(xp.shape)*b))


@pytest.mark.parametrize('h',[1,5,22])
def test_term(h):
    names,frame,axis = fixture(2015)
    dates = axis[axis>=np.datetime64('2015-01-01')][:70]
    path = trajectory(frame,names,dates[0])
    base = inputs(path,dates,h)
    values,counts = g.signals(path,dates,h,base)
    xp,f,b = base['XP'],base['OR'],np.log(base['T']/base['XP'])
    for i in (0,2):
        days,_,u,v = path[i]
        for j,t in enumerate(dates):
            old = np.intersect1d(days,dates[:j])[-h:]
            assert counts[j,i]==len(old)
            totals = np.zeros(3)
            for s in old:
                a = dates.searchsorted(s)
                n = days.searchsorted(t)
                k = h+1-(n-days.searchsorted(s))
                assert 1<=k<=h
                q = [xp[a,i],np.exp(logmean(u[:,n],v,k)),np.exp(logmean(u[:,n],v,k+1))]
                totals += b[a,i]*(np.array(q)/f[a,i]-1.)
                y = 2.
                p = np.log(f[a,i]/xp[a,i])/b[a,i]
                cont = (y/f[a,i]-1)*b[a,i]*np.array([-p,1.-p])
                assert np.isclose(cont[1]-cont[0],(y/f[a,i]-1)*b[a,i])
            np.testing.assert_allclose(values[j,i],totals,atol=1.e-13)
    bad = frame.copy()
    bad.loc[bad.date>=pd.Timestamp(dates[44]),'rv'] = 1.e5
    for alt in (bad,frame.loc[frame.date<pd.Timestamp(dates[44])]):
        limited = trajectory(alt,names,dates[0])
        part,_ = g.signals(limited,dates[:45],h,{k:a[:45] for k,a in base.items()})
        np.testing.assert_array_equal(part,values[:45])
    neutral = dict(base,T=xp,OR=xp)
    assert not g.design(g.signals(path,dates,h,neutral)[0],neutral).any()


def test_training():
    d = np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
    names = ['IRAO']+[str(i) for i in range(16)]
    x = np.ones((len(d),17,10))
    y = np.ones(x.shape[:2])*2
    y[0,1] = 0.
    v = np.tile(d[:,None]+1,(1,17))
    f = np.ones_like(y)
    sample = g.train(names,d,x,y,v,f)
    assert len(sample[0])==y.size-1 and np.min(sample[3])==0.
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError):
        g.apply([sample],d[-1]+1,x,base)
    _,rows = g.apply([sample],d[-1]+2,x,base)
    assert all(0.<a['beta']<np.log(2.) and a['gradient']<1.e-9 for a in rows)


def test_branch():
    names,panel,axis = fixture()
    symbols = {}
    for block in run.blocks(2016):
        cut,end = np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end)]
        history = trajectory(panel,names,cut)
        for h in run.f.H:
            symbols['full',h,str(block)] = inputs(history,dates,h)
    out,buf = defaultdict(list),io.BytesIO()
    run.branch('full',2016,panel,symbols,out,buf,io.BytesIO())
    assert len(out['ledger'])==225
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        others = [a for a in g.PARENTS]+['F',k+'C',k+'K']+[a+'R' for a in g.CHANNELS if a!=k]
        assert ledger[others].ne(ledger[k+'R'],axis=0).all(axis=1).any()
    assert data['counts'].groupby(['block','h','rule']).pending.sum().min()>0
    rows = run.timed_support('full',2016,panel)
    assert len(rows)==12 and sum(r['active'] for r in rows)==9
    with pytest.raises(ValueError):
        run.sufficient(rows)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
