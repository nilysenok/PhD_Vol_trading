import math
import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue675 as proj, screen675 as run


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





def test_permutations():
    import itertools
    q=np.array([[4,3,3,1]])
    opts=np.array(list(itertools.permutations([2,4,5,7])))
    z=np.array(list(itertools.product(opts,opts)))
    p=np.ones((len(z),8,4),int)
    p[:,:2]=z
    vals=proj.shares(np.repeat(q,len(z),0),p)
    assert abs(vals[:,2].mean())<1.e-14
    np.testing.assert_allclose(proj.two(q),[[1,.5,.5,0]])
    np.testing.assert_allclose(proj.two(p).sum(-1),2.)


def test_separation():
    q=np.array([[9,8,7,6]]*3)
    p=np.tile(q[:,None,:],(1,8,1))
    p[1,0]+=[0,2,-2,0]
    p[1,1]-=[0,2,-2,0]
    p[2,::2]=p[2,::2,::-1].copy()
    a=proj.shares(q,p)
    assert a[0,2]!=a[1,2]
    np.testing.assert_array_equal(a[0,[0,1,3,4]],a[1,[0,1,3,4]])
    assert a[0,0]>a[2,0] and a[0,4]==a[2,4]
    np.testing.assert_allclose(proj.shares(q[:,::-1],p[:,:,::-1])[:,:7],a[:,:7],atol=1.e-14)
    assert a[0,0]!=a[0,7]
    flat=np.ones_like(q)
    b=proj.shares(flat,p)
    assert b[0,3]<0
    np.testing.assert_allclose(b[:,3],-2*b[:,0],atol=1.e-14)
    np.testing.assert_allclose(proj.shares(flat,np.ones_like(p))[:,:4],0.,atol=1.e-14)
    with pytest.raises(ValueError):
        proj.shares(q,p[:,:7])


def test_calendar():
    names,panel,d=fixture()
    X,N,I,J,has,ok,z=proj.compute(panel,d,names)
    i=names.index('T08')
    assert J[168,i]==-1 and not ok[168,i] and z[168,i,6]==0
    assert z[170,i,6]==14
    assert z[174,i,6]==13
    assert z[174,names.index('T01'),6]==14
    j=d.searchsorted(proj.BREAK)
    assert z[j+1,i,6]==15
    before=z[174,i,[0,5,6]]
    panel.loc[panel.ticker==names[i],'rv']*=1.33
    np.testing.assert_array_equal(proj.compute(panel,d,names)[-1][174,i,[0,5,6]],before)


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
