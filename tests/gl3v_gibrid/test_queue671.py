import math
import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue671 as proj, screen671 as run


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



def params():
    return dict(ell=10.,rho=.5,ell0=8.,ell1=14.,rho0=.2,rho1=.9,
                P00=.6,P01=.4,P10=.15,P11=.85,kappa=2.)


def test_paths():
    import itertools
    r=params()
    for H in (2,6):
        S,V,A=proj.effects(r,r,H)
        for initial in (0,1):
            level,rate=0.,0.
            for path in itertools.product((0,1),repeat=H):
                p=1.
                l=v=11.
                for i,j in zip((initial,)+path,path):
                    p*=r[f'P{i}{j}']
                    l=(l+r[f'ell{j}'])/2.
                    v=10.+r[f'rho{j}']*(v-10.)
                level+=p*l
                rate+=p*v
            np.testing.assert_allclose([level,rate],10.+.5**H+np.array([S[initial,0],V[initial,0]]))
        np.testing.assert_allclose(A[0]+.5**H,1./(1+H))
        assert A[0]>A[1]
        if H==2:
            assert A[1]==0.  # two independent one-step draws equal the scalar law
        else:
            assert A[1]>0.
        assert A[0]==A[2]


@pytest.mark.parametrize('rate',[0.,.5,1.])
def test_constant(rate):
    r=dict(params(),ell0=10.,ell1=10.,rho=rate,rho0=rate,rho1=rate)
    S,V,A=proj.effects(r,r,23)
    np.testing.assert_allclose(S,0.,atol=1.e-14)
    np.testing.assert_allclose(V,0.,atol=1.e-14)
    if rate!=.5:
        assert (A==0).all()
    other=dict(params(),kappa=8.)
    S,V,A=proj.effects(r,other,23)
    assert np.any(V[:,2]!=0.)
    assert np.any(S[:,2]!=0.)==(rate!=1.)
    assert (A[2]!=A[0])==(rate==.5)


def test_contraction():
    r=params()
    s,v,a=proj.effects(dict(r,rho0=.5,rho1=.5),r,6)
    assert abs(v[:,0]).max()<1.e-14 and abs(s[0,0])>.01
    s,v,a=proj.effects(dict(r,ell0=10.,ell1=10.),r,6)
    assert s[0,0]==0. and abs(v[1,0])>.01
    z=proj.channels(np.array([9.,10.,11.]),np.full(3,10.),np.ones(3,int),r,r,23)
    assert z[0,2,0]<0. and z[1,2,0]==0. and z[2,2,0]>0.


def test_prefix():
    names,panel,d,history=build()
    start=np.datetime64('2016-01-01')
    ix=d.searchsorted(start)+30
    subset=d[(d>=start)&(d<=d[ix])]
    for cut in (False,True):
        panel2=panel.copy()
        panel2.loc[panel2.date>=d[ix],'rv']*=9.
        if cut:
            panel2=panel2.loc[panel2.date<d[ix]].copy()
        axis=d[:ix] if cut else d
        alt=proj.History(panel2,axis,names)
        for h in run.f.H:
            a=proj.extract(d,history,names,subset,start,h)[0]
            b=proj.extract(axis,alt,names,subset,start,h)[0]
            np.testing.assert_array_equal(a,b)


def test_missing():
    names,panel,d=fixture()
    panel=panel.loc[~((panel.date==d[-2])&panel.ticker.isin(names[:12]))]
    data=proj.states(panel,d,names)
    assert (data[3][-2]==-1).all()
    assert not data[5][-2].any()
    for r,i in zip(proj.fit(data,len(d)),range(17)):
        ok=data[5][data[4][:,i],i]
        assert r['n']==(ok[1:]&ok[:-1]).sum()
    assert all(len(r)==4 for r in proj.fit(data,22))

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
