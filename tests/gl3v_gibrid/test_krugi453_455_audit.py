from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked453',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi453_455.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def random():
 rng=np.random.default_rng(42);return rng.normal(size=(63,9)),rng.normal(size=9)

def manual(H,d,n):
 A=H[:,7];X=[];x=[]
 for j in range(7):
  b=np.linalg.lstsq(A[:,None],H[:,j],rcond=None)[0][0];X.append(H[:,j]-b*A);x.append(d[j]-b*d[7])
 b=np.linalg.lstsq(A[:,None],H[:,8],rcond=None)[0][0];Y=H[:,8]-b*A;y=d[8]-b*d[7];weights=[];values=[]
 for Xj,xj in zip(X,x):
  cov=sum(Xj*Y);weights.append(cov**2/(sum(Xj**2)*sum(Y**2)))
  if n==455:
   g=cov/sum(Y**2);Xj=Xj-g*Y;xj=xj-g*y
  values.append(xj/np.sqrt(sum(Xj**2)/63))
 weights=np.ones(7)/7 if n==453 else np.array(weights)/sum(weights);values=np.array(values);m=sum(weights*values)
 return np.clip([m,sum(weights*abs(values)),np.sqrt(sum(weights*(values-m)**2))],-3,3)

def test_manual_projection_no_intercept_rms_and_three_channels():
 H,d=random()
 for n in a.RULES:np.testing.assert_allclose(a.projection(H,d,n),manual(H,d,n),rtol=1e-12,atol=1e-14)

def test_permutation_and_positive_unit_scaling():
 H,d=random();order=[6,0,4,2,1,5,3,7,8];scale=np.array([.5,2,3,.3,5,1.3,1.2,2.2,3.3])
 for n in a.RULES:
  value=a.projection(H,d,n)
  np.testing.assert_allclose(a.projection(H[:,order],d[order],n),value,rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(a.projection(H*scale,d*scale,n),value,rtol=1e-12,atol=1e-14)

def test_adding_market_exposure_is_removed():
 H,d=random();add=np.array([.5,-2,1,.3,1.2,-1,.7,0.,-.8]);q=H+H[:,7,None]*add;v=d+d[7]*add
 for n in a.RULES:np.testing.assert_allclose(a.projection(q,v,n),a.projection(H,d,n),rtol=1e-12,atol=1e-14)

def test_zero_market_any_sector_rms_and_zero_Y_rules():
 H,d=random();z=H.copy();z[:,7]=0.
 for n in a.RULES:np.testing.assert_array_equal(a.projection(z,d,n),0.)
 z=H.copy();z[:,0]=z[:,7]
 for n in a.RULES:np.testing.assert_array_equal(a.projection(z,d,n),0.)
 z=H.copy();z[:,8]=0.
 assert np.any(a.projection(z,d,453)!=0)
 for n in (454,455):np.testing.assert_array_equal(a.projection(z,d,n),0.)

def test_exact_orthogonal_zero_weights_and_own_duplicate_zero_day():
 H=np.zeros((63,9));H[0,7]=1.;H[1,:7]=1.;H[2,8]=1.;d=np.ones(9)
 assert np.any(a.projection(H,d,453)!=0)
 for n in (454,455):np.testing.assert_array_equal(a.projection(H,d,n),0.)
 H=np.zeros((63,9));H[0,7]=1.;H[1,8]=1.
 for j in range(7):H[j+1,j]=1.
 assert np.any(a.projection(H,d,454)!=0)
 np.testing.assert_array_equal(a.projection(H,d,455),0.)

def test_daily_63_predecessors_missing_date_and_future_prefix():
 rng=np.random.default_rng(17);dates=pd.date_range('2000-01-01',periods=69);f=pd.DataFrame(rng.normal(size=(69,8)),index=dates,columns=a.sector.NAMES);p=pd.DataFrame(dict(ticker=['A']*69,date=dates,Y=rng.normal(size=69)))
 for n in a.RULES:
  q=a.daily(p,f,n);assert len(q)==6 and q.date.iloc[0]==dates[63]
  np.testing.assert_allclose(q[['x1','x2','x3']].iloc[0],a.projection(np.column_stack([f.iloc[:63],p.Y.iloc[:63]]),np.r_[f.iloc[63],p.Y.iloc[63]],n),rtol=1e-12,atol=1e-14)
  changed=f.copy();cut=dates[65];changed.loc[changed.index>=cut]*=7;pp=p.copy();pp.loc[pp.date>=cut,'Y']*=9
  pd.testing.assert_frame_equal(q.loc[q.date<cut],a.daily(pp,changed,n).loc[lambda r:r.date<cut],check_exact=True)
  short=a.daily(p,f.drop(index=dates[2]),n);assert len(short)==5 and short.date.iloc[0]==dates[64]


def test_features_strict_source_age_h_and_cold_start():
 frame=pd.DataFrame(dict(ticker=['A']*3,date=pd.to_datetime(['2000-01-01','2000-01-02','2000-01-03']),x1=[1.,2.,3.],x2=[2.,3.,4.],x3=[3.,4.,5.]))
 q=pd.DataFrame(dict(ticker=['A']*4,date=pd.to_datetime(['2000-01-01','2000-01-03','2000-01-10','2000-01-11'])))
 x,dates=a.source.old.features(q,frame,2);np.testing.assert_array_equal(x[0],0.);np.testing.assert_allclose(x[1],[1.5,2.5,3.5]);assert dates[1]==np.datetime64('2000-01-02');assert np.any(x[2]!=0);np.testing.assert_array_equal(x[3],0.)


def test_outer_regression_target_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.random.default_rng(42).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])


def test_decimal_source_formula_and_three_by_three_solver():
 from decimal import Decimal,localcontext
 spec=importlib.util.spec_from_file_location('d453',Path(a.__file__).with_name('precision453_decimal.py'));d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
 with localcontext() as c:
  c.prec=60
  X=np.full((64,8),Decimal(1),dtype=object);X[:,7]=Decimal(0);X[0,7]=Decimal(1);X[1,7]=Decimal(-1);X[63,:7]=Decimal(2)
  s=d.signals(pd.DataFrame(X,index=pd.date_range('2000-01-01',periods=64),columns=a.sector.NAMES));assert s.iloc[0].tolist()==[Decimal(2),Decimal(2),Decimal(0)]
  H=[[Decimal(2),Decimal(1),Decimal(0)],[Decimal(1),Decimal(3),Decimal(0)],[Decimal(0),Decimal(0),Decimal(4)]];beta=[Decimal(1),Decimal(2),Decimal(3)];rhs=[sum((u*v for u,v in zip(row,beta)),Decimal(0)) for row in H]
  got=d.solve(H,rhs)
  for x,y in zip(got,beta):assert abs(x-y)<Decimal('1e-55')
