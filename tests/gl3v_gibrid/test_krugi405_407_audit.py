from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked405',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi405_407.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def paths(count=13):
 rng=np.random.default_rng(42);return np.exp(rng.normal(0,.01,(count,51)))*100,np.exp(rng.normal(0,.01,(count,51)))*100

def test_pairs_alignment_identity_and_no_previous_day():
 op,cl=paths();g,r,previous=a.paired(op,cl)
 np.testing.assert_array_equal(g,np.log(op[:,1:]/cl[:,:-1]));np.testing.assert_array_equal(previous,np.log(cl[:,:-1]/op[:,:-1]))
 np.testing.assert_allclose(g+r,np.log(cl[:,1:]/cl[:,:-1]),rtol=1e-12,atol=1e-14)
 assert g.shape==(13,50)

def test_zero_sign_and_time_reversal():
 zero=np.zeros((13,50))
 for n in (405,406,407):np.testing.assert_array_equal(a.ratios(zero,zero,zero,n),0.)
 op,cl=paths();g,r,p=a.paired(op,cl);back=a.paired(cl[:,::-1],op[:,::-1])
 #Reversing the path changes current-bar continuation into previous-bar continuation.
 np.testing.assert_allclose(a.ratios(*back,405),a.ratios(g,r,p,406)[:,[0,2,1]],rtol=1e-12,atol=1e-14)
 inv=a.paired(1/op,1/cl)
 for n in (405,406):np.testing.assert_allclose(a.ratios(*inv,n),a.ratios(g,r,p,n)[:,[0,2,1]],rtol=1e-12,atol=1e-14)
 assert np.any(a.ratios(g,r,p,405)!=a.ratios(g,r,p,406))

def test_market_excludes_self_and_uses_full_papers():
 g=np.arange(13.)[:,None]*np.ones((13,50))*.01;r=np.ones_like(g)*.02
 q=a.ratios(g,r,r,407);i=4;m=np.delete(g,i,axis=0).mean(axis=0);e=g[i]-m;v=np.sum(g[i]**2+r[i]**2)
 np.testing.assert_allclose(q[i],[np.sum(m*m)/v,np.sum(e*e)/v,2*np.sum(e*r[i])/v],rtol=1e-12,atol=1e-14)

def frame():
 op,cl=paths();out=[]
 for i in range(13):out.append(pd.DataFrame(dict(ticker=str(i),timestamp=pd.date_range('2014-01-01 10:00',periods=51,freq='10min'),open=op[i],close=cl[i])))
 return pd.concat(out,ignore_index=True)

def test_common_calendar_missing_bar_and_unit_change():
 p=frame();universe=[str(i) for i in range(13)];bad=p.drop(p.index[0])
 for n in (405,406,407):
  assert a.daily(bad,n,universe).empty
  expected=a.daily(p,n,universe);changed=p.copy();scales=np.repeat(np.arange(1,14)*3.,51);changed['open']*=scales;changed['close']*=scales
  actual=a.daily(changed,n,universe);np.testing.assert_allclose(actual[['x1','x2','x3']],expected[['x1','x2','x3']],rtol=1e-12,atol=1e-14)
 #Different unit on another day is not an overnight return.
 second=p.copy();second.timestamp+=pd.Timedelta(days=1);second[['open','close']]*=1000
 q=a.daily(pd.concat([p,second]),405,universe)
 np.testing.assert_allclose(q.loc[q.date.eq('2014-01-01'),['x1','x2','x3']],q.loc[q.date.eq('2014-01-02'),['x1','x2','x3']],rtol=1e-12,atol=1e-14)

def test_centering_full_history_strict_query_and_future():
 dates=pd.date_range('2014-01-01',periods=70);data=pd.DataFrame(dict(ticker='A',date=dates,x1=np.arange(70.),x2=-np.arange(70.),x3=np.arange(70.)**2))
 before=a.centered(data);assert before.date.min()==dates[63]
 np.testing.assert_array_equal(before.iloc[0][['x1','x2','x3']].to_numpy(float),[32.,-32.,63**2-31**2])
 t=dates[66];query=pd.DataFrame(dict(ticker=['A','A'],date=[t,t+pd.Timedelta(days=20)]));changed=data.copy();changed.loc[changed.date.ge(t),['x1','x2','x3']]=1000
 x,d=a.old.features(query,before,2);y,e=a.old.features(query,a.centered(changed),2);np.testing.assert_array_equal(x[0],y[0]);assert d[0]<np.datetime64(t) and np.all(x[1]==0) and pd.notna(d[1])


def test_target_maturity():
 f=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=f.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(f,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[f.date.le(cut)],y[f.date.le(cut)])


def test_407_zero_own_denominator_with_nonzero_market():
 g=np.full((13,50),.01);r=np.full((13,50),.02);g[0]=0.;r[0]=0.
 np.testing.assert_array_equal(a.ratios(g,r,r,407)[0],0.)
 a.REPRODUCE_ZERO_V_BUG=True
 try:
  error=a.ratios(g,r,r,407)[0];np.testing.assert_allclose(error,[.005,.005,0.],rtol=1e-12,atol=1e-14)
 finally:a.REPRODUCE_ZERO_V_BUG=False
