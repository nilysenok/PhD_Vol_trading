"""Independent K574 tests; generated prices only, no archive reads."""
import itertools
from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
import krug571 as m

def bars(price,start='2015-03-01 10:00',offset=None):
    dates=pd.date_range(start,periods=len(price),freq='10min')
    if offset is not None:dates=dates+pd.to_timedelta(offset,unit='min')
    return pd.DataFrame(dict(timestamp=dates,close=price))

def test_exact_threshold_and_reset():
    p=[1.,2.,4.,2.,8.]
    l,z,o,age=m.exits(p,np.log(2.))
    np.testing.assert_array_equal(l,[1,1,1,1]);np.testing.assert_array_equal(z,[1,1,-1,1])
    np.testing.assert_array_equal(o,[0,0,0,.5]);assert age==0

def test_censor():
    l,z,o,age=m.exits([1.,2.,2.1,2.2],np.log(2.))
    assert list(l)==[1] and age==2
    l,z,o,age=m.exits([1.,1.,1.],np.log(2.))
    assert len(l)==0 and age==2
    assert np.isnan(list(m.measures(l,z,o,2,.1,0).values())).all()

def test_segment_ties_and_pauses():
    b=bars([1.,2.,10.,20.],offset=[0,0,10,10])
    np.testing.assert_array_equal(m.longest(b),[1.,2.])
    b=bars([1.,2.,10.,20.,40.],offset=[0,0,10,10,10])
    np.testing.assert_array_equal(m.longest(b),[10.,20.,40.])
    assert len(m.longest(b.iloc[:1]))==1
    assert len(m.longest(b.iloc[:0]))==0

@pytest.mark.parametrize('bad',[0.,-1.,np.inf,np.nan])
def test_invalid_price(bad):
    with pytest.raises(AssertionError):m.longest(bars([1.,bad]))
    with pytest.raises(AssertionError):m.exits([1.,bad],.1)

def test_duplicates_and_order():
    b=bars([1.,2.,3.])
    with pytest.raises(AssertionError):m.longest(pd.concat([b,b.iloc[:1]]))
    with pytest.raises(AssertionError):m.longest(b.iloc[::-1])
    with pytest.raises(AssertionError):m.longest(bars([1.,2.],offset=[0,1440]))

@pytest.mark.parametrize('N,S',[(1,5),(2,2),(2,4),(3,7),(4,9),(5,11)])
def test_compositions(N,S):
    observed=[]
    for cuts in itertools.combinations(range(1,S),N-1):
        lengths=np.diff((0,)+cuts+(S,))
        observed.append(Fraction(N*sum(int(l)**2 for l in lengths),S*S)-1)
    expected=Fraction((N-1)*(S-N),S*(N+1))
    assert sum(observed)/len(observed)==expected

def test_manual_contrasts():
    l=np.array([1,2,4,3]);z=np.array([1,1,-1,-1]);o=np.array([0.,.1,.2,.3]);a=np.log1p(l)
    v=m.measures(l,z,o,12,.2,.1)
    c=np.array([False,True,False]);d=np.roll(c,-1)
    assert v['x22']==m.quantize(a[1:][c].mean()-a[1:][~c].mean())
    assert v['t22']==m.quantize(a[1:][d].mean()-a[1:][~d].mean())
    assert v['duration22_mean']==m.quantize(a[1:].mean())
    assert v['x63']==m.quantize(np.mean((a-a.mean())*(o-o.mean())))
    assert v['t63']==m.quantize(np.mean((a-a.mean())*np.roll(o-o.mean(),-1)))
    assert v['age']==2

def test_no_classes_and_two_events():
    v=m.measures(np.array([1,3]),np.array([1,1]),np.array([0.,.5]),4,.1,.1)
    assert np.isnan(v['x22']) and np.isnan(v['t22'])
    assert v['x63']==-v['t63']

def test_constants():
    for l,o in [(np.ones(5,dtype=int),np.arange(5)/10),(np.arange(1,6),np.ones(5)*.1)]:
        v=m.measures(l,np.array([1,-1,1,-1,1]),o,20,.1,.1)
        assert v['x63']==v['t63']==0.
    np.testing.assert_array_equal(m.quantize([.5e-10,1.5e-10,-.5e-10]),[0.,2.e-10,-0.])

def source_sample():
    days=pd.date_range('2015-03-01',periods=28)
    p=pd.concat([bars([1.,2.,4.,2.,4.],start=str(d.date())+' 10:00') for d in days],ignore_index=True)
    s=pd.DataFrame(dict(date=days,rv=np.full(28,22*np.log(2.)**2)))
    return p,s

def test_threshold_past_only_and_physical_crop():
    p,s=source_sample();cut=s.date.iloc[25]
    a=m.daily(p,s,'a');b=m.daily(p[p.timestamp<cut],s[s.date<cut],'a')
    pd.testing.assert_frame_equal(a.loc[a.index<cut],b)
    assert a.iloc[:22].isna().all().all() and np.isfinite(a.x5.iloc[22])
    changed=s.copy();changed.loc[changed.date>=cut,'rv']=999.
    pd.testing.assert_frame_equal(a.loc[a.index<=cut],m.daily(p,changed,'a').loc[lambda t:t.index<=cut])
    changed=s.copy();changed.rv=0
    assert m.daily(p,changed,'a').isna().all().all()

def test_corporate_window():
    p,s=source_sample();shift=m.BAD-s.date.iloc[22]
    p.timestamp+=shift;s.date+=shift
    a=m.daily(p,s,'IRAO')
    assert a.iloc[22:].isna().all().all()
    assert np.isfinite(m.daily(p,s,'a').x5.iloc[22:]).all()

def test_lag_and_mutation(monkeypatch):
    p,s=source_sample();q=pd.DataFrame(dict(ticker=['a'],date=[s.date.iloc[24]]))
    outputs=[]
    for frame,src in [(p,s),(p[p.timestamp<q.date.iloc[0]],s[s.date<q.date.iloc[0]])]:
        obj=object();monkeypatch.setitem(m.STATES,id(obj),{'a':m.daily(frame,src,'a')});outputs.append(m.enrich(obj,q))
    pd.testing.assert_frame_equal(*outputs)
    assert outputs[0].N.item()==4

def test_projection_and_support():
    W=np.array([[1.,-2.,1.],[2.,-3.,2.],[3.,-4.,3.]])
    assert not m.nuisance(W,W[:,0])[2]
    a,q,on,V=m.nuisance(W,np.array([1.,2.,-4.]))
    assert on;np.testing.assert_allclose(W.T@q,0.,atol=1.e-13)
    assert m.supported(V,W).all()
    W[:,-1]+=.01
    assert not m.supported(V,W).any()

def test_zero_rank():
    W=np.zeros((32,3));a,q,on,V=m.nuisance(W,W[:,0])
    assert not on and len(V)==0 and m.supported(V,W).all()
    assert not m.supported(V,W+.1).any()

def regression_sample():
    rng=np.random.default_rng(571);n=50
    v=pd.DataFrame(rng.normal(size=(n,len(m.COLS))),columns=m.COLS)
    v['date']=pd.date_range('2014-11-01',periods=n);v['tp']=v.date+pd.Timedelta(days=1)
    v['h']=1;v['ticker']='a';v['rv']=rng.uniform(1,3,n);v['B']=1.;v['target_jump']=.1
    return v

def test_maturity_and_prediction_independent_of_target(monkeypatch):
    v=regression_sample();cut=v.tp.iloc[-2]
    monkeypatch.setattr(m.mass.prev.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.mass.prev.earlier,'controls',lambda p,c:(0,np.full(len(p),1.)))
    model=m.fit(v,cut);cropped=m.fit(v[v.tp<cut],cut)
    assert model[1][1,'a']['n']==48
    for k in m.K:
        for name in 'PVT':
            c=model[1][1,'a']['co'][k,name]
            np.testing.assert_array_equal(c['beta'],cropped[1][1,'a']['co'][k,name]['beta'])
            if name!='V':assert c['err']<=1.e-10 and c['prior']==0
    a=m.predict(v,model);b=m.predict(v.assign(rv=999,tp=pd.Timestamp('2099-01-01')),model)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(a[4],np.repeat(a[2][:,None],3,1))
    assert abs(np.log(a[0]/a[2][:,None])).max()<=1+1e-14

def test_no_direction_and_boundaries():
    rng=np.random.default_rng(571)
    for k in m.K:
        x=rng.normal(size=(60,len(m.WK[k])+2));x[:,-2]=0.
        info={'source':x,'r':rng.lognormal(size=60)}
        c=m.estimate(info,k,'P');assert not c['live'] and c['beta'][-1]==0
        x[:,-2]=rng.normal(size=60);info['r']=np.where(x[:,-2]>0,1e8,0.)
        c=m.estimate(info,k,'P');assert c['err']<=1e-10 and abs(c['beta'][-1])<=1

def test_future_bar_mutation():
    p,s=source_sample();cut=s.date.iloc[25]
    altered=p.copy();altered.loc[altered.timestamp>=cut,'close']*=1000.
    a=m.daily(p,s,'a');b=m.daily(altered,s,'a')
    pd.testing.assert_frame_equal(a.loc[a.index<cut],b.loc[b.index<cut])

def test_cold_missing_and_zero_rv(monkeypatch):
    v=regression_sample()
    monkeypatch.setattr(m.mass.prev.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.mass.prev.earlier,'controls',lambda p,c:(0,np.full(len(p),1.)))
    cold=m.fit(v,v.tp.iloc[20]);assert not cold[1]
    np.testing.assert_array_equal(m.predict(v,cold)[0],np.ones((len(v),3)))
    warm=m.fit(v,v.tp.iloc[-1]);query=v.copy();query[list(m.NEW)]=np.nan
    P,D,I,T,V,ok=m.predict(query,warm)
    assert not ok.any()
    for value in (P,T,V):np.testing.assert_array_equal(value,np.repeat(I[:,None],3,1))
    z=v.copy();z.rv=0.;z.target_jump=0.
    zero=m.fit(z,z.tp.iloc[-1]);assert zero[1][1,'a']['n']==49
    assert zero[1][1,'a']['c']>0
    assert np.isfinite(m.predict(z,zero)[0]).all()

def test_control_scalar_sums_strict():
    rng=np.random.default_rng(578)
    q=rng.normal(size=3000);r=rng.lognormal(0,3,len(q));r[0]=0.
    with np.errstate(all='raise'):
        g,h=m.slope(q,r,.2,0.)
    import math
    v=r*np.exp(-.2*q)
    np.testing.assert_allclose([g,h],[math.fsum(q*(1-v))+4.4,22+math.fsum(q*q*v)],rtol=1.e-14)
