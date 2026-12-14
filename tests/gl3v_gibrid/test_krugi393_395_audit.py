from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit393',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi393_395.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_own_beta_sign_threshold_and_empty_groups():
 m=np.linspace(-2.,2.,22*51).reshape(22,51);r=np.where(m<0,2*m,3*m)
 first,second,threshold=a.coefficients(r,m,394)
 np.testing.assert_allclose([first,second,threshold],[2.,3.,0.],rtol=1e-14)
 cut=np.median(np.abs(m));r=np.where(np.abs(m)>cut,4*m,.5*m)
 first,second,threshold=a.coefficients(r,m,395)
 np.testing.assert_allclose([first,second,threshold],[4.,.5,cut],rtol=1e-14)
 for n in (393,394,395):
  first,second,_=a.coefficients(np.ones((22,51))*2,np.ones((22,51)),n)
  np.testing.assert_allclose([first,second],[2.,2.])
  first,second,_=a.coefficients(np.ones((22,51)),np.zeros((22,51)),n)
  np.testing.assert_array_equal([first,second],[0.,0.])


def test_past_beta_threshold_and_current_day_reconstruction():
 dates=pd.bdate_range('2020-01-01',periods=23);m=np.tile(np.linspace(-2,2,51),(23,1));r=np.where(m<0,2*m,3*m)
 R=pd.DataFrame(r,index=dates);M=pd.DataFrame(m,index=dates)
 raw,diag=a.raw_channels(R,M,394)
 np.testing.assert_allclose(raw[['x2','x3']],0,atol=1e-13)
 np.testing.assert_allclose(raw.sum(axis=1),np.sum(r[-1]**2)/np.mean(np.sum(r[:22]**2,axis=1)))
 changedR=R.copy();changedM=M.copy();changedR.iloc[-1]*=50;changedM.iloc[-1]*=-100
 for n in (393,394,395):
  _,original=a.raw_channels(R,M,n);_,other=a.raw_channels(changedR,changedM,n)
  pd.testing.assert_frame_equal(original,other,check_exact=True)
 #A positive market with zero own returns in all22 past days gives zero divisor, not a fabricated channel.
 empty,_=a.raw_channels(R*0,M,393);assert empty.empty


def wide():
 days=pd.bdate_range('2020-01-01',periods=105);index=[];blocks=[]
 for d,date in enumerate(days):
  i=np.arange(51);index.extend(pd.date_range(date+pd.Timedelta(hours=10),periods=51,freq='10min'))
  blocks.append(np.column_stack([.01*np.sin(i/9)+.001*np.cos(d/7+j)+.0001*j*np.sin(d/11+i/4) for j in range(13)]))
 return pd.DataFrame(np.vstack(blocks),index=index,columns=[str(j) for j in range(13)]),days


def test_market_excludes_own_and_requires12_complete_pairs():
 W,days=wide();p=a.market(W,'0');changed=W.copy();changed['0']*=100
 np.testing.assert_array_equal(p.m,a.market(changed,'0').m)
 bad=W.copy();bad.loc[bad.index[0],'1']=np.nan
 R,M=a.full_pairs(a.market(bad,'0'));assert days[0] not in R.index
 R,M=a.full_pairs(p.iloc[:-1]);assert days[-1] not in R.index
 assert len(a.full_pairs(p)[0])==105


def test_future_centering_full_windows_stale_dates_and_clipping():
 W,days=wide();changed=W.copy();future=changed.index.normalize()>=days[90];changed.loc[future]*=-100
 query=pd.DataFrame({'ticker':['0']*4,'date':[days[20],days[86],days[90],days[-1]+pd.Timedelta(days=8)]})
 for n in (393,394,395):
  R,M=a.full_pairs(a.market(W,'0'));raw,_=a.raw_channels(R,M,n);hist={'0':a.centered(raw)}
  RR,MM=a.full_pairs(a.market(changed,'0'));other,_=a.raw_channels(RR,MM,n)
  x,source=a.query_features(query,5,hist);xx,_=a.query_features(query,5,{'0':a.centered(other)})
  np.testing.assert_array_equal(x[[0,1,3]],np.zeros((3,3)));assert np.any(x[2]!=0)
  assert pd.isna(source[0]) and source[1]==days[85] and source[-1]==days[-1]
  np.testing.assert_array_equal(x[:3],xx[:3]);assert np.abs(x).max()<=2



def test_slope_maturity_excludes_equal_and_future_targets():
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,0.,0.],[1.,1.,0.],[0.,1.,1.]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=a.slopes.regression(p,x,k);other,bb=a.slopes.regression(changed,xx,k)
  assert B[1]!=0;np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])
