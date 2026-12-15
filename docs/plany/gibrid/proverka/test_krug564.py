from itertools import combinations
import numpy as np
import pandas as pd
import pytest
import krug564 as m

def test_gates():
    for edge in ['2016-12-31','2018-12-31','2019-12-31']:
        with pytest.raises(AssertionError):m.read_raw(edge)

def norm(x):
    y=x-x.mean()
    return y/np.abs(y).sum() if np.ptp(x) else np.zeros_like(y)

def area(x,y):
    return sum(y[i]*x[j]-x[i]*y[j] for i,j in combinations(range(len(x)),2))

def test_p5():
    a=np.array([[1.,2.,-3.,-4.,.1,1000.,5.,4.,0.,3.,1.]])
    b=np.array([[-2.,0.,np.nan,1.,2.,.4,-3.,0.,3.,4.,0.]])
    ok,stats=m.p5(a,b)
    assert ok.all()
    expected=[]
    for ids in ([0,1,3,4],[6,7,8,9,10]):
        x=norm(a[0,ids]);y=norm(b[0,ids])
        expected.append([area(x,y),area(x,y[::-1])])
    np.testing.assert_allclose(stats[0,-2:],np.mean(expected,axis=0),atol=1e-14)
    a[0,5]=-100.
    np.testing.assert_array_equal(stats,m.p5(a,b)[1])
    assert m.p5(np.ones_like(a),b)[1][0,1]==1
    assert (m.p5(np.ones_like(a),b)[1][0,-2:]==0).all()
    b[0,0]=np.nan
    assert not m.p5(a,b)[0].any()

def test_p22():
    axis=np.array([10,20,30,40,60,90])
    a=np.array([[0,0,1,0.,0,0],[0,1,0,0.,1,0]])
    b=np.array([[0,0,0.,0,1,0],[1,0,0.,0,0,1]])
    mask,z=m.p22(a,b,axis)
    assert mask.tolist()==[False,True]
    assert list(z[0,:2])==[6,3]
    assert z[0,-2]==.25
    assert z[0,-1]==0
    assert m.p22(b,a,axis)[1][0,-2]==-.25
    assert not m.p22(a*0,b,axis)[0].any()
    assert not m.p22(a,b,axis*2)[0].any()
    b[0,1]=np.nan
    assert not m.p22(a,b,axis)[0].any()

def test_nonbinary():
    L=np.array([[0.,0,1],[1,0,0],[.5,.1,.25],[.25,.1,.5]])
    terms=m.p63terms(L)
    assert (terms[:2,-2]==0).all()
    assert terms[2,-2]<0 and terms[2,-2]==-terms[3,-2]
    u=np.array([.2,.9,.4,.7])
    v=np.array([.2,.6,.4,.7])
    f=lambda a:m.p63terms(np.lib.stride_tricks.sliding_window_view(a,3))[:,-2].sum()
    assert f(u)!=f(v)
    np.testing.assert_allclose(terms[:,-2],(L[:,2]-L[:,0])*(1-L).prod(1))

def test_cohort():
    d=pd.Timestamp('2016-01-11')
    periods=d+pd.to_timedelta([10,20,30,40,60],unit='min')
    tbl=pd.DataFrame(dict(a=[0,0,0,0,0],b=[1,1,1,1,1],c=[1,0,1,-1,1],d=[1,1,1,-1,1],e=[-1,1,1,np.nan,1]),index=periods)
    row=m.triple_stats(tbl)['a'].iloc[0]
    assert row.iloc[0]==2 and row.iloc[1]==3.5/16
    assert row.iloc[2]==pytest.approx((1/12+1/9)/2)
    calc=[]
    for z in [tbl.iloc[:3,1:],tbl.iloc[1:4,1:]]:
        vals=z.dropna(axis=1).to_numpy().T
        calc.append(np.mean([x*y for x,y in combinations(vals,2)],axis=0))
    assert row.iloc[3]==pytest.approx(np.mean(calc))
    changed=tbl.assign(a=10)
    pd.testing.assert_series_equal(row,m.triple_stats(changed)['a'].iloc[0])
    assert m.triple_stats(tbl.iloc[:3])['a'].empty

def dataset():
    rng=np.random.default_rng(42)
    dates=pd.date_range(end=m.BAD,periods=5)
    times=dates.repeat(12)+pd.to_timedelta(np.tile(np.arange(12)*10,len(dates)),unit='min')
    raw={x:pd.DataFrame(dict(timestamp=times,close=np.exp(rng.normal(size=len(times))))) for x in ['a','b','c','d','IRAO']}
    ret={x:m.previous_audit.returns(v,x) for x,v in raw.items()}
    assert (ret['IRAO'].index.normalize()!=m.BAD).all()
    return ret,dates

def test_future(monkeypatch):
    ret,d=dataset()
    before={x:v[v.index.normalize()<m.BAD] for x,v in ret.items()}
    first=m.features(before,{x:d[:-1] for x in ret})
    q=pd.DataFrame(dict(ticker=['a','a'],date=[d[-2],d[-1]],x5=[999.,999.]))
    expected=None
    for data in [ret,{x:v.mask(v.index.normalize()==m.BAD,1.) for x,v in ret.items()}]:
        stats=m.features(data,{x:d for x in data})
        for x in data:
            pd.testing.assert_frame_equal(stats[x].iloc[:-1],first[x])
        monkeypatch.setitem(m.STATES,id(data),stats)
        now=m.enrich(data,q)
        assert not now.columns.duplicated().any()
        np.testing.assert_array_equal(now.x22.to_numpy(),stats['a'].x22.to_numpy()[-3:-1])
        if expected is not None:pd.testing.assert_frame_equal(now,expected)
        expected=now
    assert stats['IRAO'].x22.isna().iloc[-1]
    assert stats['a'].x22.isna().iloc[0]

def test_regression(monkeypatch):
    rng=np.random.default_rng(57)
    v=pd.DataFrame(rng.normal(size=(50,len(m.COLS))),columns=m.COLS)
    v['date']=pd.date_range('2014-11-01',periods=len(v))
    v['tp']=v.date+pd.Timedelta(days=1)
    v['h']=1;v['ticker']='a';v['rv']=rng.uniform(1,3,len(v));v['B']=1.;v['target_jump']=.1
    v['x5']=2.
    monkeypatch.setattr(m.old.prev.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda p,c:(0,np.full(len(p),1.)))
    model=m.fit(v,v.tp.iloc[-2])
    z=m.fit(v.iloc[:-2],v.tp.iloc[-2])
    j=model[1][1,'a']
    assert j['n']==48
    for k in m.K:
        for name in 'PVT':
            p,beta,err,_=j['co'][k,name]
            np.testing.assert_array_equal(beta,z[1][1,'a']['co'][k,name][1])
            r=j['data'][k]
            cols=list(m.WK[k])+({'P':[f'x{k}'],'V':[],'T':[f't{k}']}[name])
            X=m.old.prev.design(v[cols].to_numpy()[:-2],p)[0]
            block=np.vstack([X*np.sqrt(r['w'])[:,None],np.sqrt(22)*np.eye(len(cols))])
            answer=np.r_[r['z']*np.sqrt(r['w']),np.zeros(len(cols))]
            np.testing.assert_allclose(beta,np.linalg.lstsq(block,answer,rcond=None)[0],atol=1e-14)
    assert j['co'][5,'P'][1][-1]==0
    x=m.predict(v,model)[0]
    np.testing.assert_array_equal(x,m.predict(v.assign(x5=3,rv=9),model)[0])
    assert (x>0).all()

def test_fixed_endpoints_nonbinary():
    series=np.array([.1,.2,.3,.4,.5])
    def statistic(p):
        return m.p63terms(np.lib.stride_tricks.sliding_window_view(p,3))[:,-2].sum()
    base=statistic(series)
    series[2]=.75
    assert abs(statistic(series)-base)>1e-4

def test_p63_does_not_require_own():
    ret,d=dataset()
    truncated={k:v[v.index.normalize()!=d[1]] if k=='a' else v for k,v in ret.items()}
    f=m.features(truncated,{t:d for t in ret})['a']
    v=m.features(ret,{t:d for t in ret})['a']
    pd.testing.assert_series_equal(f.x63,v.x63)
    assert np.isnan(f.x5.iloc[1]) and f.x22.iloc[1:3].isna().all()
