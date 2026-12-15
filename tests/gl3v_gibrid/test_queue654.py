import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue654 as proj, screen654 as run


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
    jump=panel.pivot(index='date',columns='ticker',values='jump')[names].to_numpy(float)
    return names,panel,d,np.stack([rv,jump],axis=2)


def test_bounds():
    logs=np.broadcast_to(np.array([-2.,-1.,-1.,1.,3.,0.])[:,None],(6,17)).copy()
    f=np.stack([logs,2.*logs,1.+3.*logs],axis=2)
    x,good,l,u,w,*_=proj.match(logs,f,5,np.arange(5))
    assert good.all() and (l==2).all() and (u==3).all() and (w==.5).all()
    np.testing.assert_array_equal(x[:,:,0],0.)
    assert not proj.match(logs,f,0,np.arange(1,6))[1].any()
    assert not proj.match(logs*0.,f,0,np.arange(1,6))[1].any()


def test_shape():
    def measure(r):
        r=np.array(r)
        return (r*r).sum(),max(0.,(r*r).sum()-np.pi/2*(abs(r[1:]*r[:-1])).sum())
    a=measure([0.,1.,1.,0.])
    b=measure([0.,1.,0.,1.])
    assert a[0]==b[0] and a[1]<b[1]
    names,panel,d,raw=build()
    _,shape,valid=proj.forms(d,raw,names)
    assert not valid[np.flatnonzero(d==proj.BREAK)[0]]
    assert not valid[168] and not valid[169]
    assert not valid[172] and not valid[173]
    np.testing.assert_allclose(proj.forms(d,raw*100.,names)[1],shape,atol=1.e-12)


def test_exposure():
    names,panel,d,rv = build()
    days = d[160:260]
    x,u,net,meta = proj.extract(d,rv,names,days,days[0],22)
    future = rv.copy()
    future[191:] = 0.
    early,_,past,_ = proj.signals(d,future,names,days[:32],days[0],22)
    np.testing.assert_array_equal(x[:32],early)
    np.testing.assert_array_equal(net[:32],past)
    assert u[9]==d[168]
    y,v = run.p.labels(panel,days,names,22)
    f = np.ones_like(y)
    sample = proj.sample(names,days,x,y,v,f)
    base = dict.fromkeys(proj.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        proj.apply([sample],days[-1],x,base)
    for z in proj.apply([],days[0],x,base)[0].values():
        np.testing.assert_array_equal(z,f)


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
    assert len(out['graph'])==len(out['dates'])*17
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,np.full_like(raw,np.nan))
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
