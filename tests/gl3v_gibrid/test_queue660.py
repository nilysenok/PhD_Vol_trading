import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue660 as proj, screen660 as run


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
    sources=[]
    for name in names:
        dates=d if name!='T01' else np.delete(d,[168,173])
        stamp=(dates[:,None]+np.arange(12)*np.timedelta64(10,'m')).reshape(-1)
        sources.append((stamp,np.exp(.01*np.cumsum(rng.normal(size=len(stamp))))))
    raw=proj.grid(d,sources)
    return names,panel,d,(raw,sources)


def test_order():
    from itertools import permutations
    r=np.array([[.2,*x] for x in permutations([.1,-.2,.3,-.4])])
    q=(r*r).sum(axis=1)
    bv=abs(r[:,1:]*r[:,:-1]).sum(axis=1)*np.pi/2
    z=proj.family(r,q,bv)
    np.testing.assert_allclose(z[:,:,0].mean(axis=0),0.,atol=1.e-14)
    np.testing.assert_allclose(z[:,:,0],z[:,:,2]-z[:,:,4],atol=1.e-14)
    assert np.mean(np.maximum(q-bv,0.))>max(np.mean(q-bv),0.)+1.e-6
    v=proj.family(np.ones((1,5)),np.array([5.]),np.array([2*np.pi]))
    np.testing.assert_allclose(v[:,:,0],0.,atol=1.e-14)


def test_clocks():
    names,panel,d,(arr,sources)=build()
    send=d[169:200]
    a,stamps,b,_=proj.extract(d,(arr,sources),names,send,send[0],1)
    assert not b[0,2,-1]
    for mode in ('cut','change'):
        copy=[]
        for stamp,price in sources:
            ix=stamp.searchsorted(send[-1])
            if mode=='cut':
                copy.append((stamp[:ix],price[:ix]))
            else:
                p=price.copy()
                p[ix:]=1.
                copy.append((stamp,p))
        axis=d[d<send[-1]] if mode=='cut' else d
        v=proj.grid(axis,copy)
        check=proj.extract(axis,(v,copy),names,send,send[0],1)
        for actual,prev in zip(check,(a,stamps,b)):
            np.testing.assert_array_equal(actual,prev)
    p0=sources[0][1]
    assert arr[1,0,0]==np.log(p0[12]/p0[11])
    with pytest.raises(ValueError):
        proj.transitions(sources[0][0],-p0)


def test_missing():
    a=np.ones((1,4,5))
    a[:,1]=0.
    a[:,2,3:]=np.nan
    a[:,3]=np.nan
    r,v=proj.measure(a,np.array([proj.BREAK]),['IRAO','B','C','D'])
    assert not r.any()
    np.testing.assert_array_equal(v[0,:,0],[5,5,3,0])
    a[0,0,0]=np.nan
    with pytest.raises(ValueError):
        proj.measure(a,np.array([proj.BREAK]),['IRAO','B','C','D'])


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
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,(np.full_like(raw[0],np.nan),[(st[:0],p[:0]) for st,p in raw[1]]))
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)


def test_unequal_packed_lengths():
    rng=np.random.default_rng(660)
    r=rng.normal(size=(63,17,51))
    r[:,1:,49:]=np.nan
    days=np.arange('2016-01-01','2016-03-04',dtype='datetime64[D]')
    names=list(map(str,range(17)))
    x,m=proj.measure(r,days,names)
    for j in (0,-1):
        a,b=proj.measure(r[[j]],days[[j]],names)
        np.testing.assert_array_equal(x[j],a[0])
        np.testing.assert_array_equal(m[j],b[0])
