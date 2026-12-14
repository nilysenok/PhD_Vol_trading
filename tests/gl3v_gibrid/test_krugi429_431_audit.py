from pathlib import Path
import importlib.util
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked429',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi429_431.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=['A','B']+[f'T{i}' for i in range(15)]

def version(day,amount=1.,cancel=False,record='2019-01-20',ticker='A'):
 return SimpleNamespace(known=pd.Timestamp(day),record=pd.Timestamp(record) if record else pd.NaT,amount=amount,currency='RUB',cancel=cancel,cash=amount if not cancel and record and np.isfinite(amount) and amount>0 else 0.,J=int(not cancel and bool(record) and np.isfinite(amount) and amount>0),ticker=ticker)

def trajectory():return {'old':[version('2019-01-01'),version('2019-01-03',2.),version('2019-01-06',cancel=True)],'fresh':[version('2019-01-07')]}

def test_manual_exposure_priority_and_survival():
 active,rates=a.census(trajectory(),'2019-01-07',U);base,J,stock=rates
 np.testing.assert_array_equal(base[0],0.);np.testing.assert_allclose(base[1],[0.,1/3,0.],rtol=1e-12,atol=1e-14);np.testing.assert_allclose(base[2],[1/2,0.,0.],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.signal(active,rates,'A','2019-01-07','2019-01-09',429,U),[0,1/3,0],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.signal(active,rates,'A','2019-01-07','2019-01-10',429,U),[1/3,0,0],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.signal(active,rates,'A','2019-01-07','2019-01-10',430,U),[5/12,0,0],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(J[1,1],[0,4/9,0],rtol=1e-12,atol=1e-14);np.testing.assert_allclose(stock[0,1,1],[0,77/171,0],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.signal(active,rates,'A','2019-01-07','2019-01-10',431,U),[(94/171)*(55/72),0,0],rtol=1e-12,atol=1e-14)
 assert len(active)==1


def test_d_plus_one_strict_label_boundary_and_current_activation():
 _,at=a.census(trajectory(),'2019-01-03',U);assert np.all(at[0]==0)
 _,after=a.census(trajectory(),'2019-01-04',U);assert after[0][1,1]>0
 active,at_cancel=a.census(trajectory(),'2019-01-06',U);assert active==[] and np.all(at_cancel[0][:,0]==0)
 #Known cancellation already stops activity, but its label is not learned at the same t.
 _,next_day=a.census(trajectory(),'2019-01-07',U);assert next_day[0][2,0]>0


def test_missing_fields_equal_cancellation_and_revival():
 missing=version('2019-01-01',np.nan,record=None);same=version('2019-01-03',np.nan,record=None)
 assert a.outcome(missing,same)==2
 assert a.outcome(missing,version('2019-01-03',2.,cancel=True,record=None))==0
 assert a.outcome(missing,version('2019-01-03',0.,record=None))==1
 assert a.outcome(missing,version('2019-01-03',np.nan,record='2019-02-01'))==1
 chain=[missing,version('2019-01-03',cancel=True,record=None),same,version('2019-01-05',np.nan,record=None)]
 #Use strict known ordering with a revived noncancelled version.
 chain[2]=version('2019-01-04',np.nan,record=None)
 active,rates=a.census({'x':chain},'2019-01-06',U);assert len(active)==1 and active[0].known==pd.Timestamp('2019-01-05') and active[0].J==0
 assert rates[0][:,2].sum()>0


def test_record_inclusive_pf_boundary_and_no_cash_not_cancelled():
 r=version('2019-01-07',np.nan,record='2019-01-08');active=[r];rates=(np.full((8,3),.1),np.full((2,8,3),.1),np.full((17,2,8,3),.1))
 assert a.signal(active,rates,'A','2019-01-07','2019-01-09',429,U).sum()>0
 np.testing.assert_array_equal(a.signal(active,rates,'A','2019-01-07','2019-01-10',429,U),0.)
 np.testing.assert_array_equal(a.signal(active,rates,'A','2019-01-07','2019-01-07',429,U),0.)
 assert a.census({'x':[r]},'2019-01-08',U)[0] and not a.census({'x':[r]},'2019-01-09',U)[0]


def test_unknown_future_versions_do_not_change_any_frequency():
 chains=trajectory();changed={key:list(rows) for key,rows in chains.items()};changed['old'][-1]=version('2019-01-06',1000000.,cancel=False,record=None)
 for t in ('2019-01-03','2019-01-04','2019-01-05'):
  first=a.census(chains,t,U);second=a.census(changed,t,U)
  for x,y in zip(first[1],second[1]):np.testing.assert_array_equal(x,y)
 #Even a message becoming known today cannot change today's learned frequencies.
 changed={key:list(rows) for key,rows in chains.items()};changed['old'][-1]=version('2019-01-06',1000000.,cancel=False,record=None)
 for x,y in zip(a.census(chains,'2019-01-06',U)[1],a.census(changed,'2019-01-06',U)[1]):np.testing.assert_array_equal(x,y)


def raw_rows():
 return pd.DataFrame([dict(news_id='1',ca_reference='r',publication_at_msk='2024-07-14T10:00:00',known_from_date_conservative='2024-07-15',record_date='2024-08-01',is_ca_cancelled_by_this_notice='False',dps='0.001',ticker='VTBR',currency='RUB',isin='x'),dict(news_id='2',ca_reference='r',publication_at_msk='2024-07-14T15:00:00',known_from_date_conservative='2024-07-15',record_date='2024-08-01',is_ca_cancelled_by_this_notice='False',dps='',ticker='VTBR',currency='',isin='x')])

def test_all_versions_daily_dedup_units_and_publication_known():
 p=raw_rows();v=a.versions(p);r=v[('x','r')][0];assert len(v[('x','r')])==1 and r.id=='2' and pd.isna(r.amount) and r.J==0
 r=a.versions(p.iloc[:1])[('x','r')][0];assert r.amount==5. and r.J==1
 bad=p.copy();bad.loc[0,'known_from_date_conservative']='2024-07-14'
 with pytest.raises(AssertionError):a.versions(bad)
 bad=p.iloc[:1].copy();bad['publication_at_msk']='2026-01-01T10:00:00';bad['known_from_date_conservative']='2026-01-02'
 with pytest.raises(AssertionError):a.versions(bad)


def test_2026_frequency_freeze_and_signal_switch_off():
 c={'x':[version('2025-12-29',record=None)]};first=a.census(c,'2026-01-01',U);second=a.census(c,'2026-02-03',U)
 for x,y in zip(first[1],second[1]):np.testing.assert_array_equal(x,y)
 for n in (429,430,431):np.testing.assert_array_equal(a.signal(first[0],first[1],'A','2026-01-01','2026-01-02',n,U),0.)


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
