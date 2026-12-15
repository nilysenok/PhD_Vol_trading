import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import cross620 as g, screen620 as run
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


def test_scale():
    rng = np.random.default_rng(620)
    z,b = np.exp(rng.normal(size=(2,7,17)))
    m,i,r = g.contributions(z,b).transpose(2,0,1)
    np.testing.assert_allclose((m+i).mean(axis=1),((z-1)*b).mean(axis=1))
    np.testing.assert_allclose(i,g.contributions(z+1.,b+2.)[:,:,1])
    np.testing.assert_allclose(r,g.contributions(z*9.,b)[:,:,2])
    np.testing.assert_array_equal(g.contributions(np.ones_like(z),b),0.)


@pytest.mark.parametrize('h',[1,5,22])
def test_joint_dates(h):
    names,panel,axis = fixture(2015)
    d = axis[axis>=np.datetime64('2015-02-02')][:60]
    z = np.ones((len(d),17))
    g1,g2 = [j for j in g.H if j!=h]
    table = g.completed(d,z,names)
    ix,a = g.alignment(d,table,h,d)
    assert ix[g2,0]==-1 and ix[g2+1,0]==0 and ix[g2+1,3]==-1
    assert (ix[g2+2,:5]==[1,1+g1,1+g2,0,g2]).all()
    assert ix[h+1,5]==0 and ix[h,5]==-1
    z[8,0] = 0.
    z[1,2] = np.nan
    tbl = g.completed(d,z,names)
    assert tbl[h][1]==-1 and 8 not in tbl[h]
    assert tbl[h][0]==-1
    dt = np.arange('2015-01-01','2015-02-28',dtype='datetime64[D]')
    tb = g.completed(dt,np.ones((len(dt),17)),names)
    assert 19 not in tb[1]


def test_prefix():
    names,panel,axis = fixture()
    z = panel.loc[panel.date>='2015-01-01'].pivot(index='date',columns='ticker',values='rv')[names]
    days = z.index.to_numpy('datetime64[D]')
    rv = z.to_numpy(float)
    hist = trajectory(panel,names,days[0])
    data = {h:inputs(hist,days,h) for h in g.H}
    n = 90
    mod = rv.copy()
    mod[n:] = 1.e8
    for h in g.H:
        values,clock = g.signals(days,rv,names,data,h,days)
        assert not values[0].any()
        assert np.isnat(clock[0]).all()
        assert (clock[300]<days[300]).all()
        for d,r in [(days,mod),(days[:n],rv[:n])]:
            short = g.signals(d,r,names,data,h,days[:n+1])
            np.testing.assert_array_equal(values[:n+1],short[0])
            np.testing.assert_array_equal(clock[:n+1],short[1])


def test_training():
    d = np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
    names = ['IRAO']+[str(i) for i in range(16)]
    x = np.ones((len(d),17,9))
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
    assert len(out['ledger'])==210
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        others = [a for a in g.PARENTS]+[k+'C',k+'K']+[a+'R' for a in g.CHANNELS if a!=k]
        assert ledger[others].ne(ledger[k+'R'],axis=0).all(axis=1).any()
    assert len(data['dates'])==len(axis[axis>=np.datetime64('2015-01-01')])*3
    rows = run.timed_support('full',2016,panel)
    assert len(rows)==12 and sum(r['valid'] for r in rows)==9
    with pytest.raises(ValueError):
        run.sufficient(rows)


def test_stream():
    from hashlib import sha256
    v = bytes(17*9*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,9)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,9)
