import numpy as np
import pandas as pd
import krug563 as m

def test_pava():
    from scipy.optimize import isotonic_regression
    rng=np.random.default_rng(128)
    x=rng.normal(size=(500,3))
    expected=np.array([np.clip(isotonic_regression(i,increasing=False).x,0,1) for i in x])
    np.testing.assert_allclose(m.projection(x),expected,atol=1e-15)

def test_weights():
    r=np.random.default_rng(2)
    x=r.normal(size=(35,8));y=r.normal(size=35);w=r.uniform(size=35);w[::4]=0
    z=np.column_stack([x,np.ones(len(x))])
    truth=np.linalg.lstsq(np.vstack([np.sqrt(w)[:,None]*z,np.sqrt(22)*np.eye(8,9)]),np.r_[np.sqrt(w)*y,np.zeros(8)],rcond=None)[0]
    np.testing.assert_allclose(m.ridge(x,y,w)[0],truth[:-1],atol=1e-14)
    np.testing.assert_allclose(m.ridge(x,y,w*0)[0],0)

def test_maturity():
    v=pd.DataFrame(dict(ticker=list(m.TICKERS),date=pd.date_range('2015-04-01',periods=17),tp=pd.Timestamp('2015-05-01'),h=22,rv=9.,B=1.,target_jump=0.))
    v.loc[2,'target_jump']=3
    assert m.classify(v,'2015-05-01').empty
    z=m.classify(v,'2015-05-02')
    assert z.personal563.sum()==1 and z.loc[2,'personal563']
    assert not m.classify(v.iloc[:-1],'2015-05-02').personal563.any()
    v.loc[3,'target_jump']=4
    assert m.classify(v.iloc[:-1],'2015-05-02').common563.all()
    late=v.copy();late['tp']=pd.Timestamp('2015-05-04');late['target_jump']=900
    pd.testing.assert_frame_equal(m.classify(v,'2015-05-02'),m.classify(pd.concat([v,late]),'2015-05-02'))

def test_peers():
    dates=pd.date_range(end=m.BAD,periods=26)
    rows=pd.concat([pd.DataFrame(dict(date=dates,rv=np.arange(26)+1.,ticker=t,jump=2.)) for t in ['a','b','IRAO']])
    x=m.peers(rows)['a']
    assert x.donors563.iloc[21]==0 and x.donors563.iloc[-1]==1/16 and x.donors563.iloc[-2]==2/16
    assert x.marketR.iloc[-2]==np.log(25/np.mean(np.arange(3,25)))
    pd.testing.assert_frame_equal(x,m.peers(rows.iloc[::-1])['a'].sort_index())
    prefix=rows[rows.date<m.BAD]
    pd.testing.assert_frame_equal(x.iloc[:-1],m.peers(prefix)['a'])
    rows.loc[rows.date==m.BAD,'rv']=100.
    pd.testing.assert_frame_equal(x.iloc[:-1],m.peers(rows)['a'].iloc[:-1])
    rows.loc[(rows.ticker=='b')&(rows.date==dates[8]),'rv']=0
    assert m.peers(rows)['a'].donors563.iloc[-2]==1/16

def test_zero_tail_and_rare():
    r=np.random.default_rng(2)
    v=pd.DataFrame(r.normal(size=(50,12)),columns=m.COLS)
    v['B']=1.;v['rv']=3.;v['target_jump']=0.;v['common563']=False;v['personal563']=True
    assert not m.train(v.iloc[:21])['co']
    a=m.train(v);assert a['b']==0 and np.all(a['co']['T'][0]==0)
    v.loc[5,'target_jump']=2.5
    b=m.train(v);assert b['b']==1.5 and b['meta']['personal']==1
    v['target_jump']=3.
    assert not m.train(v)['co']
    v['target_jump']=v['rv']=0.
    z=m.train(v)
    assert z['meta']['n_eff']==0 and np.all(z['co']['V22'][0]==0)

def test_gates():
    import pytest
    with pytest.raises(AssertionError):m.read_raw('2018-12-31')

def test_enumerated_partitions():
    grid=np.array(np.meshgrid(*[[-1.,0.,.3,.7,1.,2.]]*3)).reshape(3,-1).T
    for (p,a,q),y in zip(grid,m.projection(grid)):
        u,v,w=(p+a)/2,(a+q)/2,(p+a+q)/3
        choices=[np.clip(z,0,1) for z in [(p,a,q),(u,u,q),(p,v,v),(w,w,w)]]
        good=[z for z in choices if z[0]>=z[1]>=z[2]]
        expected=min(good,key=lambda z:np.sum((z-[p,a,q])**2))
        np.testing.assert_allclose(y,expected,atol=1e-14)

def test_enrichment_physical_cut(monkeypatch):
    end=pd.Timestamp("2015-03-26")
    axis=pd.date_range(end=end,periods=60)
    p=pd.concat([pd.DataFrame(dict(date=axis,ticker=t,rv=np.arange(60)+1.,jump=1.)) for t in ['a','b','c']])
    q=pd.DataFrame({'ticker':['a'],'date':[axis[-2]]})
    v=[]
    for src in [p,p[p.date<axis[-2]],p.assign(rv=np.where(p.date<axis[-2],p.rv,999))]:
        monkeypatch.setitem(m.STATES,id(src),m.peers(src))
        v.append(m.enrich(src,q))
    for other in v[1:]:pd.testing.assert_frame_equal(v[0],other)
    assert v[0].netF.iloc[0]==1/58

def test_controls(monkeypatch):
    rng=np.random.default_rng(413)
    tr=pd.DataFrame(rng.normal(size=(90,12)),columns=m.COLS)
    tr['rv']=rng.uniform(.1,7,size=len(tr));tr['B']=1.;tr['target_jump']=tr.rv*rng.uniform(size=len(tr))
    tr['personal563']=np.arange(len(tr))%2==0;tr['common563']=~tr.personal563
    queries=tr.iloc[:3].copy().assign(ticker='b',h=5)
    monkeypatch.setattr(m.old.prev.earlier,'controls',lambda q,l:(None,np.repeat(3.,len(q))))
    call=lambda v:m.predict(queries,(None,{(5,'b'):m.train(v)}))
    x=call(tr.iloc[:21]);np.testing.assert_equal(x[0],np.full((3,3),3.))
    x=call(tr.assign(target_jump=tr.rv))
    np.testing.assert_equal(x[0][:,1],x[2])
    x=call(tr)
    assert (x[0]>0).all() and (x[0][:,1]<=2*x[2]).all()
    # Queries' target variables are unused in every new model.
    queries['rv']=1e10;queries['target_jump']=0.
    again=call(tr)
    for i in range(len(x)):np.testing.assert_array_equal(x[i],again[i])
