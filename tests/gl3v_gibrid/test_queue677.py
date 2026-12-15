import math
import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue677 as proj, screen677 as run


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


def build(zero_moves=True):
    names,panel,d=fixture()
    return names,panel,d,proj.History(panel,d,names)





def test_pairs():
    from itertools import combinations
    r=np.random.default_rng(42)
    q=r.integers(1,40,(5,17,22))
    q[1,2:6,4]=0
    idx=np.arange(len(q))
    first=np.zeros(len(q),int)
    vals=proj.repeated(q,first,idx)
    for x,z in zip(q,vals):
        y=x[x.min(axis=1)>0]
        w=y/y.sum(axis=1,keepdims=True)
        def explicit(a,b):
            terms=a*b
            return sum(terms[j]*terms[k] for j in range(22) for k in range(22) if j!=k)
        ref=[explicit(w[0],w[0]),np.mean([explicit(w[0],b) for b in w[1:]]),
             np.mean([explicit(a,b) for a,b in combinations(w[1:],2)])]
        np.testing.assert_allclose(z[:3],ref,atol=1.e-14)
    np.testing.assert_allclose(proj.repeated(q[:,:,::-1],first,idx),vals,atol=1.e-14)
    with pytest.raises(ValueError):
        proj.repeated(q[:,:8],first,idx)


def test_diagonal():
    q=np.array([[6,3,3],[5,5,2]])/12
    z=proj.collision(q*q)[0]
    np.testing.assert_allclose(z[:,0],np.array([243,275])/3456)
    np.testing.assert_allclose(z[:,1],3/8)
    w=np.array([[1.,0.],[0.,0.],[.25,.25]])
    np.testing.assert_allclose(proj.collision(w)[0][:,0],[0.,0.,.125])
    own=np.array([.5,.5])
    donors=np.eye(2)
    assert proj.collision(own*donors)[0][:,0].sum()==0
    assert proj.collision(own*donors.mean(0))[0][0]>0


def test_calendar():
    names,panel,d=fixture()
    X,N,I,J,has,ok,z=proj.compute(panel,d,names)
    i=names.index('T08')
    assert J[168,i]==-1 and not ok[168,i] and z[168,i,12]==0
    assert z[170,i,12]==14
    assert int(z[170,i,15])==2**17-1-1-(1<<i)-(1<<names.index('T01'))
    assert z[174,i,12]==13
    assert z[174,names.index('T01'),12]==14
    j=d.searchsorted(proj.BREAK)
    assert z[j+1,i,12]==15
    before=z[174,i,[2,5,8,11,12,15]]
    panel.loc[panel.ticker==names[i],'rv']*=1.33
    np.testing.assert_array_equal(proj.compute(panel,d,names)[-1][174,i,[2,5,8,11,12,15]],before)


def test_scale_and_missing():
    names,panel,d=fixture()
    X,N,I,J,has,ok,z=proj.compute(panel,d,names)
    assert not ok[d==proj.BREAK,0].any()
    assert not ok[172:195,names.index('T03')].any()
    assert not ok[168,names.index('T01')]
    assert (z[~ok]==0.).all()
    panel.rv=np.rint(panel.rv*1.e12)*2.e-12
    np.testing.assert_allclose(proj.compute(panel,d,names)[-1],z,rtol=0.,atol=1.e-14)
    t,i=np.argwhere(ok)[-1]
    panel.loc[(panel.date==d[t])&(panel.ticker==names[i]),'rv']*=1.5
    np.testing.assert_allclose(proj.compute(panel,d,names)[-1][t,i],z[t,i],atol=1.e-14)


def test_future():
    names,panel,d,history=build()
    start=np.datetime64('2016-01-01')
    ix=d.searchsorted(start)+30
    subset=d[(d>=start)&(d<=d[ix])]
    xp=np.ones((len(subset),17))
    history.xp[1,subset[0]]=subset+1,xp
    with pytest.raises(ValueError,match='date'):
        history.anchor(1,subset)
    for cut in (False,True):
        panel2=panel.copy()
        panel2.loc[panel2.date>=d[ix],'rv']*=9.
        if cut:
            panel2=panel2.loc[panel2.date<d[ix]].copy()
        axis=d[:ix] if cut else d
        alt=proj.History(panel2,axis,names)
        for h in run.f.H:
            history.xp[h,subset[0]]=subset,xp
            alt.xp[h,subset[0]]=subset,xp
            a=proj.extract(d,history,names,subset,start,h)[0]
            b=proj.extract(axis,alt,names,subset,start,h)[0]
            np.testing.assert_array_equal(a,b)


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


def test_branch():
    names,panel,axis,raw = build()
    symbols = {}
    rng = np.random.default_rng(621)
    for block in run.blocks(2016):
        cut,end = np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end)]
        for h in run.f.H:
            xp = np.exp(rng.normal(0.,.1,(len(dates),17)))
            raw.xp[h,dates[0]]=dates,xp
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
    assert {'Q','FS','DA','mask'}<=set(out['graph'][0])
    assert len(out['graph'])==len(out['dates'])*17
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==36
    arc=proj.sample(names,dates,np.zeros((len(dates),17,62)),np.ones((len(dates),17)),
                    np.broadcast_to(dates[:,None]+1,(len(dates),17)))
    with pytest.raises(ValueError):
        proj.merged([arc],dates[-1])
    assert len(proj.merged([arc],dates[-1]+2)[0])==17*len(dates)
    assert all(r['row_min']>0 for r in rows)
    with pytest.raises(ValueError,match='support'):
        run.viable(rows)  # T2019 missing
    for k in proj.CHANNELS:
        for h in run.f.H:
            assert not next(r for r in rows if r['signal']==k and r['h']==h)['active']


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
    assert inspect.getclosurevars(run.run).globals['f'].H==run.f.H
    assert tuple(run.f.H)==(1,5,22)
