import math
import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue669 as proj, screen669 as run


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


def obs(z,e):
    return np.array([int(z>0),-1,-1,-1,-1,-1,z,*e],float)


def test_same_scale():
    a,b=proj.Filter(),proj.previous.Filter()
    for z in [1.2,.1,-1,1.9,8.,-1,.03]:
        x=a.step(obs(z,[1.]*3))
        y=b.step([int(z>0),int(z>1) if z>0 else -1,-1,-1,-1,-1,z])
        for i in range(3):
            np.testing.assert_array_equal(x[:,i,1],y[:,1,0])
            np.testing.assert_array_equal(x[:,i,0],x[:,i,1])
            np.testing.assert_array_equal(x[:,i,4],y[:,1,4])
            np.testing.assert_allclose(x[:,i,5],y[:,1,3],atol=1.e-14)


def test_constant_excess_and_market():
    a,b=proj.Filter(),proj.Filter()
    for k in range(8):
        scale=1.+k
        x=a.step(obs(1./scale,[scale,1.,1.]))
        y=b.step(obs(1.,[1.,1.,1.]))
        np.testing.assert_array_equal(x[:,0,0],y[:,0,0])
        np.testing.assert_array_equal(x[:,1,0],x[:,1,1])
    assert abs(x[2,0,2]-x[2,0,0])>1.e-4
    # Persistent mark shift, unchanged scale.
    assert b.step(obs(5.,[1.]*3))[2,0,0]>y[2,0,0]
    # Lagged anchor above constant Y: larger centered signal lowers f.
    q=np.array([1.,1.05,1.1])
    corrected=q/(1.+.04*(q-1.))
    assert np.all(abs(corrected[1:]-1.)<abs(q[1:]-1.))


def test_measure():
    n,s,z=3,7.,.5
    for e in (.1,1.,2.,3.):
        v=np.log(e)+proj.log_density(n,s,e*z)
        assert abs(np.exp(v)-e*(n+2)*(1+s)**(n+2)/(1+s+e*z)**(n+3))<1.e-12


def test_expiry_and_donors():
    names,panel,d=fixture()
    panel['rv']=1.
    panel.loc[(panel.ticker=='T05')&(panel.date==d[40]),'rv']=23.
    a=proj.signals(panel,d,names)[1]
    j=names.index('T05')
    assert a[63,j,9]==22/43
    assert a[63,j,11]==1.e12 and a[63,j,13]==1.
    panel['rv']*=2.
    b=proj.signals(panel,d,names)[1]
    np.testing.assert_array_equal(a[:,:,:10],b[:,:,:10])
    panel.loc[(panel.ticker!='T05')&(panel.date==d[50]),'rv']=0
    c=proj.signals(panel,d,names)[1]
    assert c[51,j,10]==0 and c[51,j,13]==1.
    assert c[50,j,10]==16
    # No self-inclusion, even when own level changes.
    panel.loc[panel.ticker=='T05','rv']=5.
    e=proj.signals(panel,d,names)[1]
    np.testing.assert_array_equal(c[:,j,13],e[:,j,13])


def test_life():
    for n in (1,5,50):
        for h in (0,2,6,23):
            assert abs(proj.survival(n,h)-math.prod(1.-2./(j+23) for j in range(n,n+h)))<1.e-13


def test_prefix():
    names,panel,d,history=build()
    send=d[184:196]
    a=proj.extract(d,history,names,send,send[0],22)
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
        for u,w in zip(a[:2]+a[2],b[:2]+b[2]):
            np.testing.assert_array_equal(u,w)
        assert a[-1]==b[-1]
    ix=np.flatnonzero(d==np.datetime64('2015-01-20'))[0]
    assert (history.x[ix:ix+23,0]==-1).all()
    assert history.count[173,names.index('T01'),0]==history.count[172,names.index('T01'),0]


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
            assert sum(r['active'] for r in rows if r['signal']==k and r['h']==h)==3


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
