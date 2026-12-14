from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked444',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi444_446.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def test_manual_projection_with_distinct_controls():
 rng=np.random.default_rng(42);ay=rng.normal(size=63);ax=rng.normal(size=63);y=rng.normal(size=63);X=rng.normal(size=(63,3));ny=.7;nx=np.array([.1,-.2,.3]);cay=.2;cax=-.4
 out=a.transfer(y,X,ay,ax,ny,nx,cay,cax);by=np.dot(ay,y)/np.dot(ay,ay);bx=np.array([np.dot(ax,X[:,j])/np.dot(ax,ax) for j in range(3)])
 ey=y-ay*by;ex=X-ax[:,None]*bx;sy=np.sqrt(np.dot(ey,ey)/63);beta=np.array([np.dot(ex[:,j],ey)/np.dot(ex[:,j],ex[:,j]) for j in range(3)])
 expected=np.clip((np.abs(ny-cay*by-beta*(nx-cax*bx))-abs(ny-cay*by))/sy,-3,3)
 np.testing.assert_allclose(out,expected,rtol=1e-12,atol=1e-14)


def test_zero_control_norm_and_zero_RMS():
 ax=np.tile([-1.,0.,1.],21);ay=ax.copy();X=np.column_stack([ax,np.arange(63.),np.arange(63.)%2]);y=np.arange(63.)%4
 for left,right in [(np.zeros(63),ax),(ay,np.zeros(63))]:np.testing.assert_array_equal(a.transfer(y,X,left,right,1.,np.ones(3),1.,1.),0.)
 np.testing.assert_array_equal(a.transfer(ay,X,ay,ax,1.,np.ones(3),1.,1.),0.)
 got=a.transfer(y,X,ay,ax,1.,np.ones(3),1.,1.);assert got[0]==0. and np.isfinite(got).all() and (abs(got)<=3).all()


def frame():
 rng=np.random.default_rng(44);u=rng.normal(size=160);return pd.DataFrame(dict(Y=np.r_[0.,u[:-1]],U=u,C=rng.normal(size=160),B=rng.normal(size=160),A=np.ones(160)),index=pd.date_range('2019-01-01',periods=160))

def test_artificial_lag_and_reverse_legs():
 p=frame();l,d=a.pairs(p.index)
 for n in (444,445,446):
  q=a.daily(p,n);assert len(q)==len(d)-63 and q.date.iloc[0]==p.index[d[63]]
  s,x=(d,l) if n==444 else (l,d) if n==445 else (d,d);v=p.to_numpy();j=63
  expected=a.transfer(v[s[j-63:j],0],v[x[j-63:j],1:4],v[s[j-63:j],4],v[x[j-63:j],4],v[s[j],0],v[x[j],1:4],v[s[j],4],v[x[j],4])
  np.testing.assert_array_equal(q.iloc[0][['x1','x2','x3']].to_numpy(float),expected)
 lag=a.daily(p,444);j=63;history=p.U.iloc[l[j-63:j]].to_numpy();current=p.U.iloc[l[j]];expected=np.clip(-abs(current-history.mean())/np.sqrt(np.mean((history-history.mean())**2)),-3,3)
 np.testing.assert_allclose(lag.x1.iloc[0],expected,rtol=1e-12,atol=1e-14)
 assert lag.x1.mean()<a.daily(p,445).x1.mean() and lag.x1.mean()<a.daily(p,446).x1.mean()


def test_missing_gap_same_dates_and_exact63_history():
 p=frame().iloc[:80].copy();p.index=pd.DatetimeIndex(list(pd.date_range('2019-01-01',periods=65))+list(pd.date_range('2019-04-01',periods=15)))
 l,d=a.pairs(p.index);assert 65 not in d and len(d)==78
 dates=[]
 for n in (444,445,446):
  q=a.daily(p,n);assert len(q)==len(d)-63 and p.index[65] not in set(q.date);dates.append(q.date)
  assert a.daily(p.iloc[:64],n).empty
 pd.testing.assert_series_equal(dates[0],dates[1],check_exact=True);pd.testing.assert_series_equal(dates[0],dates[2],check_exact=True)


def test_future_substitution_and_freshness_boundary():
 p=frame();cut=p.index[140];changed=p.copy();changed.loc[changed.index>=cut,['Y','U','C','B','A']]=1e6
 query=pd.DataFrame(dict(ticker=['A'],date=[cut]))
 for n in (444,445,446):
  old=a.daily(p,n).assign(ticker='A');new=a.daily(changed,n).assign(ticker='A')
  x,d=a.old.features(query,old,5);y,e=a.old.features(query,new,5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0)
 latest=a.daily(p,444).assign(ticker='A');day=latest.date.max();q=pd.DataFrame(dict(ticker=['A','A'],date=[day+pd.Timedelta(days=7),day+pd.Timedelta(days=8)]));x,d=a.old.features(q,latest,1);assert np.any(x[0]!=0);np.testing.assert_array_equal(x[1],0.);assert d[0]==d[1]==np.datetime64(day)


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
