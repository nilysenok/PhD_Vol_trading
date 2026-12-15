import math
import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue673 as proj, screen673 as run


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




def sample():
    x=np.array([-.8,-.4,-.2,0.,.1,.2,.3,.7])
    y=np.array([.6,.5,1.1,1.,2.,.9,1.5,.4])
    j=(y>1.).astype(int)
    return x,y,j,proj.summary(x,y,j)


def test_pieces():
    x,y,j,r=sample()
    P=r['p']+np.array([.2,0.,.1,-.1])
    low=r['m0']+np.array([0.,.1,.1,.1])
    high=r['m1']+np.array([0.,.1,0.,0.])
    z,err=proj.pieces(r,P,low,high)
    assert err<1.e-14 and z[0,0]>0. and (z[0,1:]==0.).all()
    assert z[1,0]==0. and z[1,1]>0. and abs(z[1,2])<1.e-14
    assert z[2,2]<0. and z[3,2]>0.
    with pytest.raises(ValueError):
        proj.pieces(r,P,low,low)


def test_kernels():
    x,y,j,r=sample()
    a=np.array([-.7,.7,.12,0.])
    direct,_=proj.smooth(x,y,j,r,a,'R')
    absolute,_=proj.smooth(x,y,j,r,a,'U')
    same,_=proj.smooth(x,y,j,r,a,'C')
    np.testing.assert_array_equal(absolute[0],absolute[1])
    np.testing.assert_array_equal(same[1],same[2])
    assert not np.allclose(direct[0],direct[1])
    for row,t in zip(direct,a):
        k=1.-abs(x-t)/2.
        p=(sum(k*j)+22*r['p'])/(sum(k)+22)
        m=[(sum(k[j==v]*y[j==v])+22*r['m'+str(v)])/(sum(k[j==v])+22) for v in range(2)]
        np.testing.assert_allclose(row.sum(),((1-p)*m[0]+p*m[1])/r['mu']-1.,atol=1.e-14)
    assert 'p' not in proj.summary(abs(x),y,j)
    assert 'p' not in proj.summary(np.sign(x)*.5,y,j)


def test_personal():
    names,panel,d=fixture()
    panel.rv=1.
    z=proj.states(panel,d,names)
    x,y,j=proj.pairs(z,d,0,'IRAO',len(d),23)
    assert not j.any() and (x==0).all() and (y==1.).all()
    pos=np.flatnonzero(z[4][:,0])
    count=0
    for i in range(len(pos)-23):
        if z[5][pos[i],0] and proj.BREAK not in d[pos[i:i+24]]:
            count+=1
    assert len(x)==count
    for idx in (0,2):
        data=proj.pairs(z,d,idx,names[idx],len(d),6)
        assert not data[2].any()


def test_scale():
    names,panel,d=fixture()
    z=proj.states(panel,d,names)
    panel.rv=np.rint(panel.rv*1.e12)*2.e-12
    z2=proj.states(panel,d,names)
    for i in range(17):
        for a,b in zip(proj.pairs(z,d,i,names[i],len(d),23),proj.pairs(z2,d,i,names[i],len(d),23)):
            np.testing.assert_array_equal(a,b)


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
