import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import tetrad648 as g, ratios653 as paths, queue653 as proj, screen653 as run


def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = rng.random(len(x))*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),['rv','jump']] = 0.
    return names,x,d.to_numpy('datetime64[D]')


def build():
    names,panel,d = fixture()
    rv = panel.pivot(index='date',columns='ticker',values='rv')[names].to_numpy(float)
    return names,panel,d,rv


def test_release():
    names,panel,d,rv=build()
    dates=d[160:190]
    part=rv[160:190].copy()
    part[6,1]=np.nan
    picks,ends=paths.mature(dates,part,names)
    for s,j in enumerate(picks):
        past=paths.mature(dates[:s+1],part[:s],names)[0][-1]
        assert past==j
        if j>=0:
            assert np.isfinite(part[j]).all() and (ends[j]<s).all()
    assert picks[0]==picks[1]==-1
    assert 6 not in picks and 8 not in picks
    assert dates[6]==paths.BREAK
    assert picks[7]==4 and picks[8]==4 and picks[9]==4 and picks[10]==7
    shifted=dates+np.timedelta64(365,'D')
    ordinary=paths.mature(shifted,part,names)[0]
    assert ordinary[7]==4 and ordinary[8]==5
    part[:]=0.
    assert (paths.mature(dates,part,names)[0]<0).all()


def test_exposure():
    names,panel,d,rv=build()
    days=d[160:260]
    rng=np.random.default_rng(42)
    a={h:np.exp(rng.normal(size=(len(days),17))) for h in run.f.H}
    x,meta=proj.extract(d,rv,names,days,days[0],22,a)
    for n in (1,3,7,9,10,26,60,95):
        future=rv.copy()
        future[159+n:]=0.
        f={k:v.copy() for k,v in a.items()}
        for p in f.values():
            p[n:]*=60.
        early,_=proj.extract(d,future,names,days,days[0],22,f)
        np.testing.assert_array_equal(x[:n],early[:n])
        short,_=proj.extract(d,rv,names,days[:n],days[0],22,{k:v[:n] for k,v in a.items()})
        np.testing.assert_array_equal(x[:n],short)
    sx,_=proj.extract(d,100.*rv,names,days,days[0],22,{k:v*100. for k,v in a.items()})
    np.testing.assert_allclose(sx,x,atol=1.e-12)
    z,_=proj.extract(d,rv,names,days,days[0],22,{k:v[:,::-1] for k,v in a.items()})
    assert not np.array_equal(x,z)
    q=meta[7]
    b=meta[8]
    np.testing.assert_allclose(b.mean(axis=1),0.,atol=1.e-12)
    valid=meta[0]>=0
    np.testing.assert_allclose(x[valid,0,50],(q*b).mean(axis=1))
    np.testing.assert_allclose(x[valid,:,41].mean(axis=1),0.,atol=1.e-12)
    y,v=run.p.labels(panel,days,names,22)
    sample=proj.sample(names,days,x,y,v,a[22])
    base=dict.fromkeys(proj.PARENTS,a[22])
    with pytest.raises(ValueError,match='maturity'):
        proj.apply([sample],days[-1],x,base)
    for val in proj.apply([],days[0],x,base)[0].values():
        np.testing.assert_array_equal(val,a[22])


def test_constant():
    names,panel,d,rv=build()
    days=d[300:370]
    a={h:np.ones((len(days),17)) for h in run.f.H}
    x,meta=proj.extract(d,rv,names,days,days[0],22,a)
    assert not x[:,:,[26,38,50]].any()
    assert not meta[5].any()


def test_solve():
    rng=np.random.default_rng(6)
    w=rng.uniform(size=500)
    p=rng.normal(size=(500,4))
    r=np.exp(p[:,2])
    mu,s,t,err=paths.fit(p,None,list(range(4)),r,w)
    assert t[2]<0. and err<1.e-10
    z=(p-mu)/s
    for k in range(4):
        residual=sum(p0*row[k]*(sum(row*t)+y-1.) for p0,row,y in zip(w,z,r))+22.*t[k]
        assert abs(residual)<1.e-10


def test_branch():
    names,panel,axis,raw = build()
    symbols = {}
    rng = np.random.default_rng(621)
    for block in run.blocks(2016):
        cut,end = np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end)]
        for h in run.f.H:
            xp = np.exp(rng.normal(0.,.1,(len(dates),17)))
            b = rng.normal(0.,.2,xp.shape)
            symbols['full',h,str(block)] = dict(B=xp*.94,XP=xp,T=xp*np.exp(b),
                P=xp*np.exp(.5*b),OR=xp*np.exp(.4*b))
    out,buf = defaultdict(list),io.BytesIO()
    run.branch('full',2016,panel,axis,raw,symbols,out,buf,io.BytesIO())
    assert len(out['ledger'])==345
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in proj.CHANNELS:
        assert (ledger[k+'R']!=ledger['XP']).any()
    assert len(out['graph'])==51*sum(bool(r['j']) for r in out['dates'])
    rows = run.timed_support('full',2016,panel,axis,raw,symbols)
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,np.full_like(raw,np.nan),symbols)
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
