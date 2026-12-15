import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue678 as proj, screen678 as run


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
    names,panel,d=fixture()
    rng=np.random.default_rng(59)
    raw=rng.normal(size=(len(d),17,51))
    raw[rng.random(raw.shape)<.05]=np.nan
    return names,panel,d,raw


def test_peaks_and_missing():
    x=np.ones((1,17,51))
    _,_,peak=proj.marks(x)
    assert peak[:,:,:13].all() and not peak[:,:,13:].any()
    x[:]=0.
    data,info=proj.measure(x)
    assert not data[:,:,26:32].any()
    assert (info[:,:,4]==51).all()
    assert (info[:,:,2]==0).all()
    x[:]=np.nan
    x[:,:,16:18]=.4
    _,b=proj.measure(x)
    assert not b[:,:,4].any()
    x[:,:,10]=0.
    x[:,1:10:2,16]=np.nan
    _,b=proj.measure(x)
    assert b[0,0,3]==2 and not b[0,0,4]


def test_permutations():
    import itertools
    a=np.array([[1,0,1,1,0],[1,1,-1,1,0]])
    b=np.array([[0,1,1,1,0],[0,-1,1,1,0]])
    mask=np.array([True,False,True,True,True])
    ok,values=proj.segment(a,b,mask)
    np.testing.assert_array_equal(ok,mask)
    for x,y,(sa,sb,p,fake) in zip(a[:,mask],b[:,mask],values):
        assert p==sum(x*y)
        assert fake==sum(x*np.roll(y,-1))
        v=[sum(x*perm) for perm in itertools.permutations(y)]
        assert np.mean(v)==pytest.approx(sa*sb/4.)
        if x.min()>=0 and y.min()>=0:
            assert np.var(v)==pytest.approx(sa*sb*(4-sa)*(4-sb)/48.)


def test_symmetry():
    _,_,_,raw=build()
    x=raw[:4]
    y,v=proj.measure(x)
    z,w=proj.measure(x[:,::-1])
    for j in [26,38,50]:
        np.testing.assert_allclose(y[:,:,j],z[:,::-1,j],atol=1.e-12)
        np.testing.assert_allclose(y[:,:,j]+y[:,:,j+4],y[:,:,j+2],atol=1.e-12)


def test_outside():
    x=np.zeros((1,17,51))
    x[0,0:5,1]=1.
    y,v=proj.measure(x)
    assert v[0,0,8]==v[0,0,9]==1 and y[0,0,38]>0
    x[0,1,1]=-1.
    t,_=proj.measure(x)
    assert t[0,0,38]==0.
    x[0,1,1]=1.
    x[0,0,1]=0.
    x[0,0,5]=1.
    z,w=proj.measure(x)
    np.testing.assert_array_equal(y[0,0,:50],z[0,0,:50])
    assert y[0,0,50]!=z[0,0,50] and w[0,0,9]==0
    x[0,[2,4],1]=0.
    x[0,[2,4],2]=1.
    r,u=proj.measure(x)
    np.testing.assert_array_equal(v[0,0,6:8],u[0,0,6:8])
    assert y[0,0,26]!=r[0,0,26] and u[0,0,8]==0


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


def test_driver_horizons():
    import inspect
    for driver in (run.branch,run.timed_support):
        assert inspect.getclosurevars(driver).globals['f'].H==run.f.H
    assert tuple(run.f.H)==(1,5,22)


@pytest.mark.parametrize('channel','SVA')
def test_decision(channel):
    rows=[]
    groups=[]
    for rule in proj.PARENTS+proj.MODELS:
        for period in run.blocks(2016):
            other='S' if channel!='S' else 'A'
            value={channel+'R':.8,other+'R':.2}.get(rule,1.)
            rows.append(dict(rule=rule,h=5,branch='full',block=str(period),loss=value))
        for i in range(17):
            groups.append(dict(rule=rule,h=5,key=i,axis='ticker',branch='full',dq=value/17))
    inputs=dict(ledger=pd.DataFrame(rows),groups=pd.DataFrame(groups))
    def positive():
        return run.decision(inputs).set_index('signal').loc[channel,'passed']
    assert positive()
    for c in list(proj.PARENTS)+[channel+m for m in 'LEGUC']:
        ix=inputs['ledger'].rule==c
        inputs['ledger'].loc[ix,'loss']=.7
        assert not positive()
        inputs['ledger'].loc[ix,'loss']=1.
