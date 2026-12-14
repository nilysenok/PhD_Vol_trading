from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('independent438',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi438_440.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def frame():
 p=pd.DataFrame(dict(ticker=['A','B','A','B','A','B'],date=pd.to_datetime(['2000-01-01']*2+['2000-01-03']*2+['2000-01-06']*2),tp=pd.to_datetime(['2000-01-03']*2+['2000-01-05']*2+['2000-01-07']*2),rv=[4.]*6,B=[.5]*6))
 p[a.BASE]=1.;return p,np.full(6,2.)

def test_strict_maturity_no_history_single_day():
 p,f=frame()
 for n in a.RULES:
  alpha,L,v=a.confirmation(p,f,n);np.testing.assert_array_equal(alpha[:4],0.)
  np.testing.assert_allclose(L[4:],2*np.log1p(v[0]));np.testing.assert_allclose(alpha[4:],1-np.exp(-L[4:]))
  q=p.iloc[:2];np.testing.assert_array_equal(a.confirmation(q,f[:2],n)[0],0.)

def test_market_not_sum_independent_papers_and_identical_day():
 p,f=frame();p.date=pd.to_datetime(['2000-01-01']*2+['2000-01-04']*2+['2000-01-06']*2)
 market=a.confirmation(p,f,438);personal=a.confirmation(p,f,439)
 np.testing.assert_array_equal(market[0],personal[0])
 # Adding another identical paper must not create another independent market confirmation.
 extra=p.loc[p.ticker.eq('B')].copy();extra.ticker='C';q=pd.concat([p,extra],ignore_index=True)
 np.testing.assert_array_equal(a.confirmation(q,np.full(len(q),2.),438)[0][:6],market[0])
 np.testing.assert_allclose(market[1][2:4],np.log1p(market[2][0]))

def test_direction_histories_separate_and_zero_direction_weight():
 p,f=frame();p.date=pd.to_datetime(['2000-01-01']*2+['2000-01-04']*2+['2000-01-06']*2);p.B=[1.,-1.,-1.,1.,0.,1.]
 alpha,L,v=a.confirmation(p,f,440)
 np.testing.assert_allclose(L[2:4],.5*np.log1p(v[0]));assert alpha[4]==0.
 np.testing.assert_allclose(L[5],1.5*np.log1p(v[0]))

def test_direction_market_excludes_opposite_sign():
 p,f=frame();p.date=pd.to_datetime(['2000-01-01']*2+['2000-01-04']*2+['2000-01-06']*2);p.B=[1.,-1.,1.,-1.,1.,-1.]
 baseline=a.confirmation(p,f,440);f[1::2]=.1
 modified=a.confirmation(p,f,440)
 np.testing.assert_array_equal(baseline[0][::2],modified[0][::2]);assert modified[0][3]==0.

def test_zero_correction_and_negative_confirmation():
 p,f=frame();p.B=0.
 for n in a.RULES:
  alpha,L,v=a.confirmation(p,p[a.BASE],n);np.testing.assert_array_equal(alpha,0.);np.testing.assert_array_equal(L,0.);np.testing.assert_array_equal(v,0.)
 p.B=.2;f[:]=.1
 for n in a.RULES:np.testing.assert_array_equal(a.confirmation(p,f,n)[0],0.)

def test_future_change_and_removal_no_effect_on_past():
 p,f=frame();cut=pd.Timestamp('2000-01-05');mask=p.date.le(cut).to_numpy();future=p.tp.ge(cut).to_numpy()
 for n in a.RULES:
  before=a.confirmation(p,f,n)[0][mask];modified=p.copy();modified.loc[future,['rv','B']]=[1e4,-5.];ff=f.copy();ff[future]=.01
  np.testing.assert_array_equal(before,a.confirmation(modified,ff,n)[0][mask])
  np.testing.assert_array_equal(before,a.confirmation(p,f,n,~future)[0][mask])

def test_lookup_empty_and_same_day_reordering_duplicate_guard():
 assert a.lookup([],[],pd.to_datetime(['2000-01-01'])).tolist()==[0.]
 p,f=frame()
 for n in a.RULES:
  x=a.confirmation(p,f,n)[0];perm=np.array([1,0,3,2,5,4]);y=a.confirmation(p.iloc[perm].reset_index(drop=True),f[perm],n)[0]
  np.testing.assert_array_equal(y,x[perm])
 with pytest.raises(AssertionError):a.confirmation(pd.concat([p,p.iloc[:1]]),np.r_[f,2.],438)


def decimal_module():
 spec=importlib.util.spec_from_file_location('r439',Path(a.__file__).with_name('krugi438_440_decimal_r439.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_decimal_personal_matches_manual_60_digit_one_event_and_float_boundary():
 from decimal import Decimal,localcontext
 d=decimal_module();p,f=frame();p.date=pd.to_datetime(['2000-01-01']*2+['2000-01-04']*2+['2000-01-06']*2)
 alpha,L=d.confirmation(p,f)
 with localcontext() as c:
  c.prec=60;z0=Decimal(4);z1=Decimal(2);delta=(z0-z0.ln()-1)-(z1-z1.ln()-1);v=delta/(1+abs(delta));evidence=(1+v).ln()
  assert alpha[2]==float(1-(-evidence).exp());assert L[2]==float(evidence)
  assert alpha[4]==float(1-(-2*evidence).exp());assert L[4]==float(2*evidence)
 np.testing.assert_array_equal(alpha[:2],0.)


def test_decimal_strict_history_future_mutation_removal_and_no_history():
 d=decimal_module();p,f=frame();cut=pd.Timestamp('2000-01-05');future=p.tp.ge(cut).to_numpy();query=p.date.le(cut).to_numpy();base=d.confirmation(p,f)[0]
 modified=p.copy();modified.loc[future,'rv']*=1000.
 np.testing.assert_array_equal(base[query],d.confirmation(modified,f)[0][query])
 np.testing.assert_array_equal(base[query],d.confirmation(p,f,~future)[0][query])
 np.testing.assert_array_equal(d.confirmation(p,f,np.zeros(len(p),dtype=bool))[0],0.)
