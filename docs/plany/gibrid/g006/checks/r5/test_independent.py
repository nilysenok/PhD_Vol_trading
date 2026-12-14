from pathlib import Path
from fractions import Fraction
import math
import numpy as np
import pandas as pd
import pytest
import independent as a
HERE=Path(__file__).resolve().parent

def fixture():
 q=pd.read_csv(HERE.parent/'r3/SYNTHETIC_QUERY.csv',parse_dates=['date'],float_precision='round_trip');h=pd.read_csv(HERE.parent/'r3/SYNTHETIC_HISTORY.csv',parse_dates=['date','tp'],float_precision='round_trip');return q,h,sorted(q.ticker.unique())

def test_exact_repeats_R4_and_typical():
 q,h,names=fixture();p=a.predict(q,h,names);r=a.r4.predict(q,h)
 for x,y in [('M','M0'),('B_M','B'),('D_M','D'),('t','dbar')]:np.testing.assert_array_equal(p[x],r[y])

def test_future_cut_mutation_boundary_and_short_facts():
 q,h,names=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);p=a.predict(q,h,names);cut=h.loc[h.date.lt('2018-04-01')&h.tp.lt('2018-04-01')];pd.testing.assert_frame_equal(p,a.predict(q,cut,names),check_exact=True);changed=h.copy();changed.loc[changed.tp.ge('2018-04-01'),'rv']=1e10;changed['rv1']=0.;changed['rv5']=1e20;pd.testing.assert_frame_equal(p,a.predict(q,changed,names),check_exact=True);assert h.tp.eq('2018-04-01').any()

def test_assignments_all_others_once_each_and_permutation():
 names=[f'A{x:02}' for x in range(17)];donors=a.assignments(names)
 for name,other in donors.items():assert len(other)==16 and len(set(other))==16 and set(other)==set(names)-{name}
 for k in range(16):assert sorted(row[k] for row in donors.values())==names
 assert a.assignments(names[::-1])==donors


def test_strict_four_links_for_Z():
 q,h,names=fixture();q=q.iloc[:1].copy();q[['F','G','f1','g1','f5','g5']]=[3.,4.,1.,1.,2.,2.];assert a.predict(q,h,names).Z.iloc[0]
 for left,right in [('f1','f5'),('f5','F'),('g1','g5'),('g5','G')]:
  changed=q.copy();changed[left]=changed[right];assert not a.predict(changed,h,names).Z.iloc[0]


def test_current_short_replacement_preserves_base_typical_assignments():
 q,h,names=fixture();p=a.predict(q,h,names);q[['f1','g1','f5','g5']]=[.001,100.,.5,2.];other=a.predict(q,h,names)
 for col in ['M','C','a','t']+[f'{p}_{l}' for l in ['M','C'] for p in ['B','T','A']+[f'X{k}' for k in range(1,17)]]:np.testing.assert_array_equal(p[col],other[col])

def test_identical_typical_amplitudes_all_X_equal_T():
 q,h,names=fixture();h=h.loc[h.date.eq(h.date.min())].copy();h[a.NAMES]=1.;h['f1']=.5;h['rv']=1.5;q[a.NAMES]=1.;p=a.predict(q,h,names)
 for level in ['M','C']:
  for k in range(1,17):np.testing.assert_array_equal(p[f'X{k}_{level}'],p[f'T_{level}'])


def test_cold_start_and_previously_unseen_name_in_list():
 q,h,names=fixture();p=a.predict(q,h.iloc[:0],names);assert p[['N','n','Ni','Nall','a','t']].eq(0).all().all()
 for col in a.RULES+['M','C']:np.testing.assert_array_equal(p[col],q.F)
 q=q.iloc[:1].copy();h=h.loc[~h.ticker.eq(q.ticker.iloc[0])];p=a.predict(q,h,names);assert p.Ni.iloc[0]==0 and p.n.iloc[0]==0;assert p.t.iloc[0]==p.a.iloc[0]


def test_scale_and_row_permutations():
 q,h,names=fixture();p=a.predict(q,h,names);q1=q.copy();h1=h.copy();q1[a.NAMES]*=16.;h1[a.NAMES+['rv']]*=16.;got=a.predict(q1,h1,names)
 for col in a.RULES+['M','C','L0','U0','L1']:np.testing.assert_array_equal(p[col]*16,got[col])
 for col in ['s','N','n','Ni','Nall','Z','d','a','t']:np.testing.assert_array_equal(p[col],got[col])
 got=a.predict(q.sample(frac=1,random_state=8),h.sample(frac=1,random_state=9),names[::-1]).sort_values(['ticker','date']).reset_index(drop=True);pd.testing.assert_frame_equal(p.sort_values(['ticker','date']).reset_index(drop=True),got,check_exact=True)


def test_invalid_names_sources_duplicate_and_queries():
 q,h,names=fixture()
 for invalid in [names[:-1],names+['NEW'],names[:-1]+[names[0]]]:
  with pytest.raises(AssertionError):a.predict(q,h,invalid)
 for bad in [q.assign(rv=1.),q.assign(F=np.nan),q.assign(g1=0.),pd.concat([q,q.iloc[:1]],ignore_index=True)]:
  with pytest.raises(AssertionError):a.predict(bad,h,names)
 with pytest.raises(AssertionError):a.predict(q,pd.concat([h,h.iloc[:1]],ignore_index=True),names)


def test_ZG_postrow_identities_and_loss_average_not_mean_forecast():
 q,h,names=fixture();h.rv=.01*h.F;p=a.predict(q,h,names);different=False
 for i,row in p.iterrows():
  y=.25+(i%13)/3
  def loss(v):r=y/v;return r-math.log(r)-1
  for l in ['M','C']:
   B,T,ZG=[loss(row[f'{x}_{l}']) for x in ['B','T','ZG']];assert abs((B-ZG)-row.Z*(B-T))<1e-10;assert abs((T-ZG)+(1-row.Z)*(B-T))<1e-10
   preds=[row[f'X{k}_{l}'] for k in range(1,17)];average=math.fsum(loss(v) for v in preds)/16;wrong=loss(math.fsum(preds)/16);different |= abs(average-wrong)>1e-10
 assert different


def test_common_calibration_minimizes_multiplier_QLIKE():
 q,h,names=fixture();q=q.iloc[:1].copy();q.F=1.;p=a.predict(q,h,names);history=h.loc[h.date.lt('2018-04-01')&h.tp.lt('2018-04-01')];z=[a.frac(row.rv)/a.frac(row.F) for row in history.itertuples()];num=sum(z,Fraction(0))+17;den=len(z)+17;c=num/den;assert p.C.iloc[0]==float(c)
 for v,sgn in [(c*Fraction(99,100),-1),(c,0),(c*Fraction(101,100),1)]:assert (den*v-num>0)-(den*v-num<0)==sgn


def test_collapsed_interval_keeps_lower_relaxation_and_narrow_exact_values():
 q=pd.read_csv(HERE.parent/'r3/NEAR_QUERY.csv',parse_dates=['date'],float_precision='round_trip');h=pd.read_csv(HERE.parent/'r3/NEAR_HISTORY.csv',parse_dates=['date','tp'],float_precision='round_trip');names=['A']+[f'N{i:02}' for i in range(16)];p=a.predict(q,h,names);assert p.s.iloc[0]==0 and p.d.iloc[0]>0 and p.a.iloc[0]>0;assert p.B_M.iloc[0]==p.D_M.iloc[0]==1.


def test_future_queries_not_needed():
 q,h,names=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);p=a.predict(q,h,names);pd.testing.assert_frame_equal(p,a.predict(q,h.loc[h.date.lt(q.date.min())],names),check_exact=True)

def test_calendar_zeros_and_short_quotes_before_fact_filter():
 calendar=pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2018-01-01')+pd.Timedelta(days=j),rv=0. if j in [9,24] else float(j+1)) for t in ['A','B'] for j in range(40) if not(t=='B' and j==2)]);raw={}
 for h in (1,5,22):
  rows=[]
  for paper,g in calendar.groupby('ticker'):
   for pos in range(len(g)-h):rows.append(dict(ticker=paper,date=g.date.iloc[pos],tp=g.date.iloc[pos+h],rv=g.rv.iloc[pos+h],f=1.+h/100))
  p=pd.DataFrame(rows).sort_values(['ticker','date']).reset_index(drop=True);raw[h]=(p,p.copy())
 a.r3.check_calendar(raw,calendar);q,facts=a.r3.join_quotes(raw);assert len(q)==int(raw[22][0].rv.gt(0).sum())
 with pytest.raises(AssertionError):a.r3.check_calendar(raw,calendar.loc[calendar.rv.gt(0)])
 modified={h:(x.copy(),y.copy()) for h,(x,y) in raw.items()}
 for h in (1,5):
  for p in modified[h]:p.rv=0.
 pd.testing.assert_frame_equal(q,a.r3.join_quotes(modified)[0],check_exact=True)
 missing={**raw,1:(raw[1][0].iloc[1:].copy(),raw[1][1].iloc[1:].copy())}
 with pytest.raises(AssertionError):a.r3.join_quotes(missing)

def test_exact_zero_control_contrast_when_every_forecast_identical():
 from audit_val import aggregate
 q,h,names=fixture();p=a.predict(q,h,names);facts=pd.read_csv(HERE.parent/'r3/SYNTHETIC_FACTS.csv',parse_dates=['date','tp'],float_precision='round_trip');p=p.merge(facts,on=['ticker','date'],validate='one_to_one');p[a.RULES]=1.;p.Z=False;s,by_name,score=aggregate(p)
 for l in ['M','C']:assert s[f'Xmean_T_{l}'].eq(0).all() and by_name[f'Xmean_T_{l}'].eq(0).all()
