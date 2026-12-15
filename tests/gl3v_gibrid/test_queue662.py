import io
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue662 as proj, screen662 as run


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
    return names,panel,d,proj.assemble(d,sources,names)


def test_seven_vs_eight():
    r=np.random.default_rng(42).normal(size=(3,17,5))
    tm=np.zeros((3,17,2),dtype=int)
    tm[:,9:]=7
    tm[1,8,0]=1
    tm[2,8,1]=1
    x,g,t=proj.signals(r,tm,np.ones((3,17),bool))
    assert np.all(g[0,:9,5]==1) and not g[0,9:,5].any()
    assert not g[1:,:,5].any()
    assert g[0,0,3]==510 and not t[:,0,0].any()
    assert not x[1:].any()
    assert not proj.signals(r,tm,np.zeros((3,17),bool))[0].any()


def test_history():
    rng=np.random.default_rng(91)
    r=rng.normal(size=(27,17,5))
    tm=np.zeros((27,17,2),dtype=int)
    ok=rng.random((27,17))<.2
    ok[:,:10]=True
    x,g,t=proj.signals(r,tm,ok)
    for i,j in [(0,3),(8,9),(9,14)]:
        num=den=0.
        count=0
        for k in range(len(r)):
            if ok[k,i] and ok[k,j]:
                avail=np.flatnonzero(ok[k])
                donors=avail[avail!=i]
                z=r[k,j,0]-np.median(r[k,donors,0])
                e=r[k,i,1]-np.median(r[k,donors,1])
                num+=e*z
                den+=z*z
                count+=1
                beta=t[k-1,i,donors,1] if k else np.zeros(len(donors))
                d=r[k,donors,0]-np.median(r[k,donors,0])
                assert abs(g[k,i,12]-np.mean(d*(beta-beta.mean())))<1.e-13
                assert abs(g[k,i,13]-np.mean(d*np.roll(beta-beta.mean(),1)))<1.e-13
            assert t[k,i,j,0]==count and abs(t[k,i,j,1]-num/(22+den))<1.e-14
    u=proj.signals(-r,tm,ok)
    np.testing.assert_array_equal(x,u[0])
    r[:]=0.
    r[:,0,0]=2.
    x,g,t=proj.signals(r,tm,ok)
    assert not g[:,0,9].any() and np.all(g[:,1,9]>0.)
    assert not g[:,:,12:15].any()


def test_break():
    d=np.arange('2014-12-01','2015-03-01',dtype='datetime64[D]')
    info=np.ones((len(d),2,16))
    info[10,1,1]=0.
    times=np.zeros((len(d),2,2))
    names=['IRAO','B']
    s=proj.scales(info,times,d,names)
    assert not s[:22].any()
    assert s[22,1]==np.sqrt(21/22)
    k=d.searchsorted(proj.BREAK)
    assert not s[k+1:k+23,0].any() and s[k+23,0]==1.


def test_clocks():
    names,panel,d,raw=build()
    send=d[169:200]
    a=proj.extract(d,raw,names,send,send[0],1)
    assert not a[2][0,2,5]
    for mode in ('cut','change'):
        copy=[]
        for stamp,price,op in raw[0]:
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
        v=proj.assemble(axis,copy,names)
        check=proj.extract(axis,v,names,send,send[0],1)
        for actual,prev in zip(check,a):
            np.testing.assert_array_equal(actual,prev)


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
    assert len(out['pair'])==5*17*17
    arc=proj.sample(names,dates,raw[1][0][-len(dates):],np.ones((len(dates),17)),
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
