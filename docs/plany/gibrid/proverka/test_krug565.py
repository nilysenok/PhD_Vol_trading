"""Independent K568 synthetic validation; no real readers invoked by tests."""
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
import krug565 as m


def test_data_gates():
    for end in ('2016-12-31','2018-12-31','2019-12-31'):
        with pytest.raises(AssertionError):m.read_raw(end)


def test_ranks_boundary_ties_and_cyclic_history():
    e=np.full((1,1,22),np.nan);u=e.copy();e[0,0,::2]=np.arange(11);u[0,0,::2]=np.arange(1,12)
    n,a,w,x,t,selected=m.matching(e,u,np.array([[5.]]),np.array([[6.]]))
    assert n.item()==11 and a.item()==.5 and w.item()==0 and x.item()==0
    assert t.item()==pytest.approx(.4)
    np.testing.assert_array_equal(np.flatnonzero(selected[0,0]),np.array([3,4,5,6,7])*2)
    n,a,w,x,t,selected=m.matching(e,u,np.array([[10.]]),np.array([[6.]]))
    assert x.item()==1 and t.item()==.5
    e[0,0,::2]=0.;u[0,0,::2]=6.
    result=m.matching(e,u,np.array([[0.]]),np.array([[6.]]))
    assert result[1].item()==.5 and result[3].item()==result[4].item()==0 and result[-1].sum()==11


def test_daily_pairs_triples_and_missing_slots():
    n=np.full((1,51),11);a=np.zeros((1,51));w=np.zeros((1,51));x=np.zeros((1,51));r=np.zeros((1,51))
    x[0,:3]=[1,-1,.3];w[0,:2]=[.5,-.5];r[0,:2]=[-.1,.1];valid=np.ones((1,51),bool)
    z=m.summarize(n,a,w,x,-x,r,r*r,valid).iloc[0]
    assert z.x22==2 and z.t22==-2
    np.testing.assert_allclose(z[list(m.ADDITIONAL[22])],[.3/51,1.,.5,1/51**2])
    assert z.x63==pytest.approx(-1.3/49) and z.t63==pytest.approx(-.3/49)
    r[:]=0;z=m.summarize(n,a,w,x,-x,r,r*r,valid).iloc[0];assert np.isnan(z.x22)
    holes=np.zeros((1,51),bool);holes[:,::2]=True
    z=m.summarize(n,a,w,x,-x,r,r*r,holes).iloc[0];assert np.isnan(z.x63) and np.isfinite(z.x5)
    holes[:]=False;holes[:,:23]=True
    assert m.summarize(n,a,w,x,-x,r,r*r,holes).isna().all().all()


def sample(days=70):
    dates=pd.bdate_range('2014-11-03',periods=days);day=np.arange(days)[:,None];slot=np.arange(51)[None,:]
    op=100.+slot+day/10;ret=.01*((slot%5)-2)*(1+day/70)
    cl=op*np.exp(ret);vol=100+50*np.sin(day+slot)
    stamp=(dates.to_numpy()[:,None]+pd.to_timedelta(600+10*np.arange(51),unit='min').to_numpy()).ravel()
    return pd.DataFrame(dict(timestamp=stamp,open=op.ravel(),high=(np.maximum(op,cl)*1.01).ravel(),
        low=(np.minimum(op,cl)*.99).ravel(),close=cl.ravel(),volume=vol.ravel())),dates


def test_prefix_current_future_and_exact_previous_date(monkeypatch):
    bars,dates=sample();before=m.features(bars,dates,'a');cut=dates[40]
    prefix=bars[bars.timestamp.dt.normalize().lt(cut)].copy()
    pd.testing.assert_frame_equal(before.iloc[:40],m.features(prefix,dates[:40],'a'),check_exact=True)
    changed=bars.copy();later=changed.timestamp.dt.normalize().ge(cut)
    changed.loc[later,['open','close','high','low']]*=2.
    second=m.features(changed,dates,'a')
    pd.testing.assert_frame_equal(before.iloc[:40],second.iloc[:40],check_exact=True)
    marker=object();monkeypatch.setitem(m.STATES,id(marker),{'a':before})
    query=pd.DataFrame(dict(ticker=['a'],date=[cut],h=[1]))
    first=m.enrich(marker,query)
    monkeypatch.setitem(m.STATES,id(marker),{'a':second})
    pd.testing.assert_frame_equal(first,m.enrich(marker,query),check_exact=True)
    np.testing.assert_array_equal(first.x5,[before.x5.iloc[39]])
    second.loc[dates[39]]=np.nan;monkeypatch.setitem(m.STATES,id(marker),{'a':second})
    assert np.isnan(m.enrich(marker,query).x5.iloc[0])


def test_units_holes_zero_bodies_and_irAO_restart():
    bars,dates=sample(90);normal=m.features(bars,dates,'a')
    scaled=bars.copy();scaled[['open','close','high','low']]*=2.;scaled.volume*=.25
    pd.testing.assert_frame_equal(normal,m.features(scaled,dates,'a'),check_exact=True)
    missing=bars.copy();missing.loc[missing.timestamp.dt.normalize().isin(dates[28:40]),'volume']=0.
    assert m.features(missing,dates,'a').loc[dates[40]].isna().all()
    assert normal.loc[dates[40]].notna().all()
    iro=m.features(bars,dates,'IRAO');assert iro.loc[m.BAD].isna().all()
    assert iro.loc[(iro.index>m.BAD)&(iro.index<=m.BAD+pd.Timedelta(days=14))].isna().all().all()
    assert iro.loc[iro.index>m.BAD+pd.Timedelta(days=18),'x5'].notna().any()
    flat=bars.copy();flat['close']=flat.open;flat['high']=flat.open*1.01;flat['low']=flat.open*.99
    z=m.features(flat,dates,'a');assert z.x22.isna().all()
    np.testing.assert_array_equal(z.x5,z.t5);np.testing.assert_array_equal(z.x63,z.t63)
    constant=flat.copy();constant[['open','close']]=100.;constant['high']=101.;constant['low']=99.;constant['volume']=1.
    pure=m.features(constant,dates,'a');assert pure.x5.dropna().eq(0.).all() and pure.x63.dropna().eq(0.).all()
    assert z.loc[z.x5.notna(),m.COMMON[4]].eq(1.).all()


def test_invalid_quotes_stop():
    bars,dates=sample(12)
    for column,value in [('volume',-1.),('close',0.),('high',1.)]:
        bad=bars.copy();bad.loc[0,column]=value
        with pytest.raises(AssertionError):m.features(bad,dates,'a')
    bad=bars.copy();bad.loc[1,'timestamp']=bad.timestamp.iloc[0]
    with pytest.raises(AssertionError):m.features(bad,dates,'a')


def test_regression_strict_maturity_augmented_lstsq_and_constant(monkeypatch):
    rng=np.random.default_rng(57);v=pd.DataFrame(rng.normal(size=(50,len(m.COLS))),columns=m.COLS)
    v['date']=pd.date_range('2014-11-01',periods=len(v));v['tp']=v.date+pd.Timedelta(days=1)
    v['h']=1;v['ticker']='a';v['rv']=rng.uniform(1,3,len(v));v['B']=1.;v['target_jump']=.1;v['x5']=2.
    monkeypatch.setattr(m.old.prev.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda p,c:(0,np.full(len(p),1.)))
    cut=v.tp.iloc[-2];model=m.fit(v,cut);trim=m.fit(v[v.tp.lt(cut)],cut)
    changed=v.copy();changed.loc[changed.tp.ge(cut),'rv']=1.e12;future=m.fit(changed,cut)
    job=model[1][1,'a'];assert job['n']==48
    for k in m.K:
        for name in 'PVT':
            param,beta,err,_=job['co'][k,name]
            np.testing.assert_array_equal(beta,trim[1][1,'a']['co'][k,name][1])
            np.testing.assert_array_equal(beta,future[1][1,'a']['co'][k,name][1])
            cols=list(m.WK[k])+({'P':[f'x{k}'],'V':[],'T':[f't{k}']}[name])
            X=m.old.prev.design(v[cols].to_numpy()[:48],param)[0];info=job['data'][k]
            A=np.vstack([X*np.sqrt(info['w'])[:,None],np.sqrt(22)*np.eye(len(cols))])
            b=np.r_[info['z']*np.sqrt(info['w']),np.zeros(len(cols))]
            np.testing.assert_allclose(beta,np.linalg.lstsq(A,b,rcond=None)[0],atol=1.e-14)
            assert err<=1.e-9*max(1.,np.max(abs(np.einsum('ij,i->j',X,info['w']*info['z']))))
    assert job['co'][5,'P'][1][-1]==0
    np.testing.assert_array_equal(m.predict(v,model)[0],m.predict(v.assign(x5=3,rv=9),model)[0])
    assert (m.predict(v,model)[0]>0).all()
