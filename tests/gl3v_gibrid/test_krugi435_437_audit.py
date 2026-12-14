from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked435',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi435_437.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[f'T{i:02}' for i in range(17)]

def test_analytic_pair_labels_manual_zero_and_bounds():
 z=np.array([[5.,3.,2.]+[1.]*14]);C,P,D=a.labels(z)
 np.testing.assert_array_equal(D[0,:3],[3/16,3/16,2/16]);np.testing.assert_array_equal(P[0,:3],1/8);np.testing.assert_array_equal(C+D,z)
 np.testing.assert_array_equal(D[P==0],0.);assert (D<=np.maximum(z-1,0)).all()
 z=np.ones((1,17));z[0,0]=100.;C,P,D=a.labels(z);np.testing.assert_array_equal(P,0.);np.testing.assert_array_equal(D,0.);np.testing.assert_array_equal(C,z)


def test_name_permutation_and_common_pair_minimum():
 z=np.arange(1.,35.).reshape(2,17);perm=np.random.default_rng(42).permutation(17)
 for original,changed in zip(a.labels(z),a.labels(z[:,perm])):np.testing.assert_array_equal(changed,original[:,perm])
 #All equally above1: D=r and P=1, leaving ordinary C=1.
 C,P,D=a.labels(np.full((1,17),5.));np.testing.assert_array_equal(C,1.);np.testing.assert_array_equal(P,1.);np.testing.assert_array_equal(D,4.)


def test_state_half_others_boundary_and_empty_history():
 panel=pd.DataFrame(np.ones((4,17)),index=pd.date_range('2019-01-01',periods=4),columns=U)
 for row,count in enumerate((0,1,8,9)):panel.iloc[row,:count]=2.
 q=pd.DataFrame(dict(ticker=[U[0],U[0],U[-1],U[0],U[-1]],date=pd.to_datetime(['2019-01-01','2019-01-04','2019-01-04','2019-01-05','2019-01-05'])))
 g,d=a.groups(q,panel);np.testing.assert_array_equal(g,[4,1,2,3,2]);assert pd.isna(d[0]) and (d[1:]<q.date.to_numpy()[1:]).all()


def test_weighted_severity_denominator_and_repeated_prior():
 fit=pd.DataFrame(dict(ticker=[U[0]],tp=pd.to_datetime(['2019-01-01'])));q=pd.DataFrame(dict(ticker=[U[0],U[1]],date=pd.to_datetime(['2019-01-02']*2)))
 got=a.estimate(fit,np.array([2.]),np.array([.5]),np.array([0]),q,np.array([0,0]),5,0.)
 A=2/17.5;G=(2+17*A)/17.5;local=(2+5*G)/5.5
 np.testing.assert_allclose(got,[local,G],rtol=1e-12,atol=1e-14)
 #A count-of-positive denominator would produce another result.
 other=a.estimate(fit,np.array([2.]),np.array([1.]),np.array([0]),q,np.array([0,0]),5,0.);assert not np.array_equal(got,other)
 zero=a.estimate(fit,np.array([2.]),np.array([.5]),np.array([0]),q.assign(date=pd.Timestamp('2019-01-01')),np.array([0,0]),5,0.);np.testing.assert_array_equal(zero,0.)


def test_empty_history_and_inactive_steps():
 fit=pd.DataFrame({'ticker':pd.Series(dtype=str),'tp':pd.Series(dtype='datetime64[ns]'),'group':pd.Series(dtype=int),'normal_target':pd.Series(dtype=float),'prob_target':pd.Series(dtype=float),'size_target':pd.Series(dtype=float)})
 query=pd.DataFrame(dict(ticker=[U[0]],date=pd.to_datetime(['2019-01-01'])))
 values,unconditional=a.estimate_all(fit,query,np.array([4]),22)
 np.testing.assert_array_equal(np.column_stack(values),[[1.,0.,0.]])
 for n in (435,436,437):
  x,B=a.log_channels(values,unconditional,n);np.testing.assert_array_equal(x,0.);np.testing.assert_array_equal(B,0.)
 c=[np.array([2.]),np.array([.5]),np.array([3.])];u=[np.array([1.]),np.array([.2]),np.array([2.])]
 for n in (435,436):
  x,B=a.log_channels(c,u,n)
  if n==435:np.testing.assert_array_equal(x[:,1:],0.)
  else:np.testing.assert_array_equal(x[:,2],0.)


def test_incomplete_targets_keep_query_rows_and_future_excluded():
 base=pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2018-12-01'),tp=d,rv=float(i+1),H152_P22=1.) for d in pd.to_datetime(['2019-01-01','2019-01-02']) for i,t in enumerate(U)])
 base=base.loc[~(base.tp.eq('2019-01-02')&base.ticker.eq(U[0]))].reset_index(drop=True);panel=a.full_panel(base,U);assert len(panel)==1
 fit=a.training(base,panel);assert len(fit)==17 and len(base)==33
 q=pd.DataFrame(dict(ticker=[U[0]],date=pd.to_datetime(['2019-01-01'])));g,d=a.groups(q,panel);v,u=a.estimate_all(fit,q,g,5)
 #Targets on query date are not yet mature, including all17 complete rows.
 np.testing.assert_array_equal(np.column_stack(v),[[1.,0.,0.]])
 changed=fit.copy();changed[['normal_target','prob_target','size_target']]=[1e9,1.,1e9]
 for first,second in zip(a.estimate_all(fit,q,g,5)[0],a.estimate_all(changed,q,g,5)[0]):np.testing.assert_array_equal(first,second)

 #Nonempty-history future substitution: delete one future outcome and alter its other labels.
 whole=pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2018-12-01'),tp=d,rv=float(i+2),H152_P22=1.) for d in pd.date_range('2019-01-01',periods=3) for i,t in enumerate(U)])
 query=pd.DataFrame(dict(ticker=[U[0]],date=pd.to_datetime(['2019-01-03'])))
 future=whole.loc[~(whole.tp.eq('2019-01-03')&whole.ticker.eq(U[0]))].copy();future.loc[future.tp.eq('2019-01-03'),'rv']=1e10
 left=a.full_panel(whole,U);right=a.full_panel(future,U);gl,dl=a.groups(query,left);gr,dr=a.groups(query,right);np.testing.assert_array_equal(gl,gr);np.testing.assert_array_equal(dl,dr)
 vl,ul=a.estimate_all(a.training(whole,left),query,gl,5);vr,ur=a.estimate_all(a.training(future,right),query,gr,5)
 for x,y in zip(vl+ul,vr+ur):np.testing.assert_array_equal(x,y)
 assert np.any(np.column_stack(vl)!=np.array([[1.,0.,0.]]))
