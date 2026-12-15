import io
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue661 as proj, screen661 as run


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
    rng=np.random.default_rng(59)
    sources=[]
    for name in names:
        dates=d if name!='T01' else np.delete(d,[168,173])
        stamp=(dates[:,None]+np.arange(12)*np.timedelta64(10,'m')).reshape(-1)
        close=np.exp(.01*np.cumsum(rng.normal(size=len(stamp))))
        op=close*np.exp(.003*rng.normal(size=len(stamp)))
        if zero_moves:
            op[::84]=close[::84]
        sources.append((stamp,close,op))
    return names,panel,d,(proj.grid(d,sources),sources)


def test_symmetry():
    g=np.array([.5,-.4,.4,0.,0.])
    a=np.array([-.5,.2,.3,0.,.1])
    z=np.array([.2,.3,.2,0.,0.])
    def f(g,a,z):
        return proj.family(g,a,g+a,z,-z,np.ones(5),np.zeros(5))[0][:,:,0]
    v=f(g,a,z)
    np.testing.assert_array_equal(f(a,g,z),v*[1,-1,-1])
    np.testing.assert_array_equal(f(-g,-a,-z),v*[1,1,-1])
    assert (v[0]>0).all() and not v[3:].any()


def test_rank():
    names,panel,d,raw=build()
    send=d[5:68]
    x,_,_,_=proj.extract(d,raw,names,send,send[0],5)
    arc=proj.sample(names,send,x,np.ones(x.shape[:2]),np.broadcast_to(d[10:73,None],x.shape[:2]))
    with pytest.raises(ValueError):
        proj.merged([arc],d[72])
    arc=proj.merged([arc],d[73])
    old=arc[4].copy()
    past,new,rows=proj.project(arc,x)
    assert [r['rank'] for r in rows]==[10,11,11]
    for j in range(3):
        z=proj.contrast(past,j,'R')
        for mode in 'LEGUC':
            assert abs(math.fsum(z*proj.contrast(past,j,mode)))<1.e-10
    np.testing.assert_array_equal(arc[4],old)
    assert all(r['rank']==0 for r in proj.project((*arc[:4],np.zeros_like(old)),x)[2])


def test_continuous_collinearity():
    names,panel,d,raw=build(False)
    rows=run.timed_support('full',2016,panel,d,raw)
    assert sum(r['active'] for r in rows)==9
    for row in rows:
        if row['block']!='2015Q1' and row['signal']!='S':
            assert row['rank']==10 and not row['active']


def test_time():
    names,panel,d,(arr,sources)=build()
    assert not arr[1][0].any()
    stamp,p,op=sources[0]
    cp=stamp.copy()
    cp[13]+=np.timedelta64(1,'m')
    grid=proj.grid(d,[(cp,p,op)])
    assert not grid[1][1,0,2] and grid[1][2,0,2]
    with pytest.raises(ValueError):
        proj.opens(d,[(stamp,p,-op)])


def test_clocks():
    names,panel,d,(arr,sources)=build()
    send=d[169:200]
    a,stamps,b,_=proj.extract(d,(arr,sources),names,send,send[0],1)
    assert not b[0,2,9]
    for mode in ('cut','change'):
        copy=[]
        for stamp,price,op in sources:
            ix=stamp.searchsorted(send[-1])
            if mode=='cut':
                copy.append((stamp[:ix],price[:ix],op[:ix]))
            else:
                p=price.copy()
                p[ix:]=1.
                o=op.copy()
                o[ix:]=1.
                copy.append((stamp,p,o))
        axis=d[d<send[-1]] if mode=='cut' else d
        v=proj.grid(axis,copy)
        check=proj.extract(axis,(v,copy),names,send,send[0],1)
        for actual,prev in zip(check,(a,stamps,b)):
            np.testing.assert_array_equal(actual,prev)
    p0=sources[0][1]
    assert arr[0][1,0,0]==np.log(p0[12]/p0[11])
    with pytest.raises(ValueError):
        proj.transitions(sources[0][0],-p0)


def test_missing():
    a=np.ones((1,4,5))
    a[:,1]=0.
    a[:,2,3:]=np.nan
    a[:,3]=np.nan
    r,v=proj.measure((a,np.ones((1,4,3))),np.array([proj.BREAK]),['IRAO','B','C','D'])
    assert not r.any()
    np.testing.assert_array_equal(v[0,:,0],[5,5,3,0])
    a[0,0,0]=np.nan
    with pytest.raises(ValueError):
        proj.measure((a,np.ones((1,4,3))),np.array([proj.BREAK]),['IRAO','B','C','D'])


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
    empty = run.timed_support('full',2016,panel,axis,((np.full_like(raw[0][0],np.nan),np.zeros_like(raw[0][1])),[(st[:0],p[:0],o[:0]) for st,p,o in raw[1]]))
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
    rng=np.random.default_rng(661)
    r=rng.normal(size=(63,17,51))
    r[:,1:,49:]=np.nan
    days=np.arange('2016-01-01','2016-03-04',dtype='datetime64[D]')
    names=list(map(str,range(17)))
    meta=np.stack((r[:,:,0],np.zeros_like(r[:,:,0]),np.ones_like(r[:,:,0])),axis=-1)
    x,m=proj.measure((r,meta),days,names)
    for j in (0,-1):
        a,b=proj.measure((r[[j]],meta[[j]]),days[[j]],names)
        np.testing.assert_array_equal(x[j],a[0])
        np.testing.assert_array_equal(m[j],b[0])
