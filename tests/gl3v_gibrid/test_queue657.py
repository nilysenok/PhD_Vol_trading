import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue657 as g,screen657 as s


def toy(n=39):
    rng=np.random.default_rng(42)
    base={h:{m:np.exp(rng.normal(size=(n,17))) for m in g.PARENTS} for h in g.H}
    dates=np.arange(np.datetime64('2015-02-01'),np.datetime64('2015-02-01')+n)
    names=[f'T{j:02}' for j in range(17)]
    panel=pd.DataFrame(dict(ticker=np.tile(names,n),date=np.repeat(dates,17),
                            rv=np.exp(rng.normal(size=n*17))))
    return dates,names,panel,base


def sample():
    d,n,p,b=toy(53)
    x=g.features(b)
    lab=s.targets(p,n,d[-1],d)
    lab[0][0][0,0]=0.
    lab[1][0][2,4]=1.e6
    return d,n,b,x,g.sample(n,d,x,b,lab)


def test_tensor():
    d,n,b,x,sm=sample()
    co,a,mu=g.fit([sm],d[-1]+1)
    k,i,_,_,e,f,p,_=g.merge([sm],d[-1]+1)
    for m in g.MODES:
        for j in (0,15,34,50):
            h,t=divmod(j,17)
            w=(1.+(i==((t+int(m=='L'))%17)))*(1.+(k==h))/4
            if m=='I':
                w[i!=t]=0.
            if m=='H':
                w[k!=h]=0.
            ref=((p*e*w)[:,None]*g.design(f,m)).sum(axis=0)
            np.testing.assert_allclose(co[m][j],ref,rtol=1.e-11,atol=1.e-11)
    assert a['gain']>0. and len(mu)==51
    pred,parts=g.apply(x,b,co,a['t'])
    assert abs(parts.sum(axis=-1)).max()<=.2+1.e-15
    assert (e==-1.).any() and not np.allclose(co['L'],co['R'])


def test_support_and_clock():
    d,n,b,x,sm=sample()
    with pytest.raises(ValueError):
        g.fit([sm],d[-1])
    keep=sm[1]!=0
    assert g.fit([tuple(v[keep] for v in sm)],d[-1]+1)[1]['t']==0.
    info=g.fit([],d[0])[1]
    assert info['N']==0 and not info['active']
    with pytest.raises(ValueError):
        s.viable([dict(block=str(y),branch=t,passed=0) for t,y in s.ENDS])


def test_agreement():
    _,_,base,x,_=sample()
    z=x.copy()
    z[...,9:11]*=2.
    z[...,15:]*=2.
    np.testing.assert_array_equal(g.design(x,'Z'),g.design(z,'Z'))
    for b in base.values():
        b['T']=b['B']
    x=g.features(base)
    assert not x[...,15:].any()
    assert not g.kernel('H')[:17,17:].any()
    assert np.all(np.diag(g.kernel('I'))==1.)
    base[1]['T'][0,0]=0.
    with pytest.raises(ValueError):
        g.features(base)


def test_future():
    d,n,p,b=toy(70)
    for cut in (1,43,59):
        before=s.targets(p,n,d[cut-1],d[:cut])
        short=s.truncate(b,cut)
        for obj in b.values():
            for z in obj.values():
                z[cut:]=99.
        p.loc[p.date>d[cut-1],'rv']=999.
        new=s.targets(p.loc[p.date<=d[cut-1]],n,d[cut-1],d[:cut])
        for a,v in zip(before,new):
            for i,j in zip(a,v):
                np.testing.assert_array_equal(i,j)
        np.testing.assert_array_equal(g.features(b)[:,:cut],g.features(short))


def test_opposite():
    d,n,b,x,sm=sample()
    co,a,_=g.fit([sm],d[-1]+1)
    pred,parts=g.apply(x,b,co,a['t'])
    for j,h in enumerate(g.H):
        d0=b[h]['XP']/pred[h]['R']-1.
        y=b[h]['XP']*(1.+d0)
        rows=list(g.transport(y,pred[h],parts[j],n))
        assert sum(r['gain'] for r in rows)<0.
    t=np.array([1.e-8,-1.e-8])
    np.testing.assert_allclose(t-np.log1p(t),t*t/2,rtol=1.e-7,atol=0.)


def test_chain():
    d,n,p,b=toy(64)
    tag='full'
    data={}
    frames=[p.assign(date=pd.date_range('2014-10-01',periods=64).repeat(17))]
    for block in s.blocks(2016):
        dates=pd.date_range(block.start_time,periods=64)
        frames.append(p.assign(date=dates.repeat(17)))
        for h in g.H:
            data[tag,h,str(block)]=b[h]
    out={k:[] for k in ('ledger','moments','fit','features','counts','gains','groups','decomposition','transfer')}
    s.branch(tag,2016,pd.concat(frames,ignore_index=True).assign(jump=0.),data,out,s.io.BytesIO(),s.io.BytesIO())
    assert len(out['ledger'])==225
    assert len(out['moments'])==255
    assert len(s.decision({k:pd.DataFrame(v) for k,v in out.items()}))==3
