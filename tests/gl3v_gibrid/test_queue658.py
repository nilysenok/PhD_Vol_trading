import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue658 as g,screen658 as s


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


def test_orthogonal():
    u,w,uw=[g.matrix(x+'R') for x in 'SVA']
    np.testing.assert_array_equal(uw,u*w)
    np.testing.assert_allclose(6./17+u/3+9*w/34+uw/4,g.matrix('F'),atol=1.e-15)
    for kernel in [u,w,uw]:
        np.testing.assert_allclose(kernel.sum(axis=0),0.,atol=2.e-14)
        assert np.min(np.linalg.eigvalsh(kernel))>-1.e-13
    np.testing.assert_array_equal(g.matrix('AL').reshape(3,17,51),np.roll(uw.reshape(3,17,51),-1,axis=1))
    assert not g.matrix('SL')[:17,17:].any()
    assert not g.matrix('VL')[0,1:17].any()


def test_shock():
    ec,rows=g.center(np.array([2,2,3]),np.array([.5,.25,.25]),np.array([1.,4.,8.]))
    np.testing.assert_array_equal(ec,[-1.,2.,0.])
    assert len(rows)==2
    ec,_=g.center(np.array([1,1]),np.array([.99,.01]),np.array([0.,100.]))
    assert np.sum(abs(ec)*[.99,.01])>1.9


def test_tensor():
    d,n,b,x,sm=sample()
    co,a,mu,dates=g.fit([sm],d[-1]+1)
    k,i,_,v,e,f,p,_=g.merge([sm],d[-1]+1)
    ec=e.copy()
    for day in np.unique(v):
        sel=v==day
        ec[sel]-=np.average(e[sel],weights=p[sel])
    assert len(dates)==len(np.unique(v))
    for m in g.MODES:
        for j in (0,15,34,50):
            w=g.matrix(m)[j,k*17+i]
            ref=((p*(ec if m[-1]=='E' else e)*w)[:,None]*g.design(f,'R')).sum(axis=0)
            if m[-1]=='K':
                ref[1:]=0.
            if m[-1]=='D':
                ref[0]=0.
            np.testing.assert_allclose(co[m][j],ref,rtol=1.e-10,atol=1.e-10)
    assert a['gainSR']>0. and len(mu)==51
    pred,parts=g.apply(x,b,co,a['t'])
    assert all(abs(z).max()<=.2+1.e-15 for z in parts.values())
    assert (e==-1.).any() and not np.allclose(co['AL'],co['AR'])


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
    out={k:[] for k in ('ledger','moments','fit','target','features','counts','gains','groups','decomposition','transfer')}
    s.branch(tag,2016,pd.concat(frames,ignore_index=True).assign(jump=0.),data,out,s.io.BytesIO(),s.io.BytesIO())
    assert len(out['ledger'])==330
    assert len(out['moments'])==255
    assert len(s.decision({k:pd.DataFrame(v) for k,v in out.items()}))==9
