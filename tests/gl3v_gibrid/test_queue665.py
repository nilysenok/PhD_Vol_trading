import math
import io
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue665 as proj, screen665 as run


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


def test_kernels():
    from itertools import product
    p=np.arange(1,17,dtype=float).reshape(4,4)
    p/=p.sum(axis=1,keepdims=True)
    for start in (2,3):
        mass=np.zeros(5)
        for trail in product(range(4),repeat=4):
            path=(start,)+trail
            weight=math.prod(p[a,b] for a,b in zip(path,path[1:]))
            if start==2:
                for k,(a,b) in enumerate(zip(path,path[1:]),1):
                    if a<2<=b:
                        break
                    if b%2:
                        mass[k]+=weight
                        break
            else:
                d=1
                for a,b in zip(path,path[1:4]):
                    if a<2<=b or not b%2:
                        break
                    d+=1
                mass[:d]+=weight/d
        result=proj.kernels(p,4)
        np.testing.assert_allclose(mass,result['p' if start==2 else 'K'],atol=1.e-14)
        assert abs(result['Kgeo'].sum()-1.)<1.e-14
    obs=proj.kernels(p,4)
    assert obs['p'][2]<obs['p_free'][2]


def test_short_horizon():
    p=np.arange(1,17,dtype=float).reshape(4,4)
    p/=p.sum(axis=1,keepdims=True)
    k=proj.kernels(p)
    v=proj.levels(p,np.ones((4,4)),p,k,k,2)
    np.testing.assert_allclose(v[:,0],np.r_[p[:2,2],0.,0.]*k['p'][1])
    np.testing.assert_array_equal(v[:,11],v[:,12])
    np.testing.assert_array_equal(v[:,15],v[:,16])
    np.testing.assert_allclose(v[:,14],np.sum(p*p[None,:,3],axis=1))
    # A geometric duration distributes unit mass differently from occupancy.
    o=np.r_[.4**np.arange(44),0.]
    assert not np.allclose(proj.expected(o),o/o.sum())


def test_fit_gap():
    x=np.array([[0,-1,2,1]]*17).T
    n,p,a=proj.fit(x)
    assert np.all(n[:,2,1]==1) and n.sum()==17
    np.testing.assert_array_equal(a[0,0],p[0])


def test_mutation():
    names,panel,d,raw=build()
    send=d[169:200]
    a=proj.extract(d,raw,names,send,send[0],22)
    for mode in ('cut','change'):
        clip=panel.copy()
        idx=clip.date>=send[-1]
        if mode=='cut':
            clip=clip.loc[~idx].copy()
        else:
            clip.loc[idx,'rv']=1.e-6
        axis=d[d<send[-1]] if mode=='cut' else d
        v=proj.History(clip,axis,names)
        b=proj.extract(axis,v,names,send,send[0],22)
        for u,w in zip(a[:3],b[:3]):
            np.testing.assert_array_equal(u,w)
        np.testing.assert_array_equal(a[3][1],b[3][1])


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
    assert sum(r['active'] for r in rows if r['h']!=22)==18
    assert not any(r['active'] for r in rows if r['h']==22)
    with pytest.raises(ValueError):
        run.viable(rows)
    # A persistent process must retain distinct entry risks after 23 steps.
    p=np.array([[.91,.05,.02,.02],[.2,.72,.01,.07],[.01,.01,.88,.1],[.02,.02,.3,.66]])
    k=proj.kernels(p)
    v=proj.levels(p,np.ones((4,4)),p,k,k,23)
    assert np.ptp(v[:,12])>1.e-5
    assert np.max(abs(v[:,12]-v[:,16]))>1.e-6
    assert len(out['transitions'])==5*17*16
    assert len(out['levels'])==5*17*4*3
    arc=proj.sample(names,dates,np.zeros((len(dates),17,62)),np.ones((len(dates),17)),
                    np.broadcast_to(dates[:,None]+1,(len(dates),17)))
    with pytest.raises(ValueError):
        proj.merged([arc],dates[-1])
    assert len(proj.merged([arc],dates[-1]+2)[0])==17*len(dates)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)


def test_persistent_panel():
    names,panel,d,history=build()
    rng=np.random.default_rng(855)
    # Correlated blocks create persistent high and low breadth.
    f=np.repeat(rng.normal(size=len(d)//7+1),7)[:len(d)]
    lookup=pd.Series(f,index=d)
    panel['rv']=np.exp(panel.date.map(lookup).to_numpy())*panel.rv
    raw=proj.History(panel,d,names)
    rows=run.timed_support('full',2016,panel,d,raw)
    assert sum(r['active'] for r in rows)==24
    assert {r['daysR'] for r in rows if r['block']=='2015Q2' and r['h']==22}=={14}
    # Independent positive control without the synthetic break.
    names=['A00']+names[1:]
    panel.loc[panel.ticker=='IRAO','ticker']='A00'
    raw=proj.History(panel,d,names)
    rows=run.timed_support('full',2016,panel,d,raw)
    assert sum(r['active'] for r in rows)==24
    # Second synthetic intervention: remove the T03 zero only in the positive control.
    panel.loc[panel.rv==0.,'rv']=1.
    raw=proj.History(panel,d,names)
    rows=run.timed_support('full',2016,panel,d,raw)
    assert sum(r['active'] for r in rows)==27
