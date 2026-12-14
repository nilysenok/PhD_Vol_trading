from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction
import math
import numpy as np
import pandas as pd
import pytest
import independent as a
HERE=Path(__file__).resolve().parent

def fixture():
 q=pd.read_csv(HERE.parent/'r3/SYNTHETIC_QUERY.csv',parse_dates=['date']);h=pd.read_csv(HERE.parent/'r3/SYNTHETIC_HISTORY.csv',parse_dates=['date','tp']);return q,h

def test_exact_repeats_r3():
 q,h=fixture();p=a.predict(q,h);r=a.r3.predict(q,h)
 for x,y in [('M0','m0'),('B','P00'),('E','P01')]:np.testing.assert_array_equal(p[x],r[y])
 np.testing.assert_array_equal(p.N,r.N0);np.testing.assert_array_equal(p.n,r.n0)

def test_maturity_prefix_boundary_mutation_and_short_facts():
 q,h=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);p=a.predict(q,h);cut=h.loc[h.date.lt('2018-04-01')&h.tp.lt('2018-04-01')];pd.testing.assert_frame_equal(p,a.predict(q,cut),check_exact=True)
 changed=h.copy();changed.loc[changed.tp.ge('2018-04-01'),'rv']=1e10;changed['rv1']=0;changed['rv5']=1e20;pd.testing.assert_frame_equal(p,a.predict(q,changed),check_exact=True)
 assert h.tp.eq('2018-04-01').any()

def test_zero_width_current_and_historical():
 q,h=fixture();q[a.NAMES]=1.;p=a.predict(q,h)
 for col in ['E','W','R']:np.testing.assert_array_equal(p[col],p.B)
 np.testing.assert_allclose(p.S,p['T'],rtol=0,atol=0);assert p.v1.eq(0).all()
 h[a.NAMES]=1.;p=a.predict(q,h);assert p.v0.eq(0).all() and p.a0.eq(.5).all() and p.a1.eq(.5).all()

def test_empty_history_and_empty_direction_or_personal():
 q,h=fixture();p=a.predict(q,h.iloc[:0]);assert p[['N','n','Ni','dbar','ubar']].eq(0).all().all()
 for name in a.RULES:np.testing.assert_array_equal(p[name],q.F)
 q=q.iloc[:1].copy();q['ticker']='NEW';q.F=2.;q.G=1.;h.F=1.;h.G=2.;p=a.predict(q,h);assert p.N.iloc[0]==0 and p.n.iloc[0]==0 and p.Ni.iloc[0]==0;assert p.M0.iloc[0]==2.;assert p.dbar.iloc[0]>0 or p.ubar.iloc[0]>0

def test_current_short_replacement_preserves_level_base_typical():
 q,h=fixture();p=a.predict(q,h);q[['f1','g1','f5','g5']]=[.001,100.,.5,2.];changed=a.predict(q,h)
 for col in ['M0','B','T','dbar','ubar','N','n','Ni']:np.testing.assert_array_equal(p[col],changed[col])

def test_power_two_scale_and_permutations():
 q,h=fixture();p=a.predict(q,h);q1=q.copy();h1=h.copy();q1[a.NAMES]*=16.;h1[a.NAMES+['rv']]*=16.;got=a.predict(q1,h1)
 for col in a.RULES+['L0','U0','L1','U1']:np.testing.assert_array_equal(p[col]*16,got[col])
 for col in ['d','u','dbar','ubar','v0','v1','a0','a1','below','above','inside']:np.testing.assert_array_equal(p[col],got[col])
 shuffled=a.predict(q.sample(frac=1,random_state=8),h.sample(frac=1,random_state=9)).sort_values(['ticker','date']).reset_index(drop=True);pd.testing.assert_frame_equal(p.sort_values(['ticker','date']).reset_index(drop=True),shuffled,check_exact=True)


def test_near_exact_regime_and_unrounded_logs():
 q=pd.read_csv(HERE.parent/'r3/NEAR_QUERY.csv',parse_dates=['date']);h=pd.read_csv(HERE.parent/'r3/NEAR_HISTORY.csv',parse_dates=['date','tp']);p=a.predict(q,h);assert p.below.iloc[0] and p.M0.iloc[0]==p.L0.iloc[0]==1.;assert p.down.iloc[0] and p.d.iloc[0]>0
 assert p.v0.iloc[0]>0


def test_reflection_and_exact_actual_bounds():
 row=pd.Series(dict(F=2.,G=4.,f1=1.,g1=16.,f5=2.,g5=4.))
 p=a.rules(row,Fraction(3,2),Decimal(0),Decimal(0));ref=a.rules(row,Fraction(16,3),Decimal(0),Decimal(0));assert p['D']==p['E']==1.5 and p['U']==p['B']==2.;assert ref['R']==8/p['E']
 p=a.rules(row,Fraction(100),Decimal(0),Decimal(0));assert p['E']==p['U']==16. and p['D']==4. and p['R']==8.


def test_postrow_decomposition_and_interaction():
 q,h=fixture();p=a.predict(q,h)
 for i,row in p.iterrows():
  y=.25+(i%13)/3
  def loss(c):r=y/row[c];return r-math.log(r)-1
  assert abs((loss('B')-loss('E'))-((loss('B')-loss('D'))+(loss('B')-loss('U'))))<1e-10
  assert abs(((loss('W')-loss('E'))-(loss('T')-loss('S')))-((loss('S')-loss('E'))-(loss('T')-loss('W'))))<1e-10
  if row.below:assert row.E==row.D and row.U==row.B
  elif row.above:assert row.E==row.U and row.D==row.B
  else:assert row.B==row.D==row.U==row.E


def test_invalid_query_duplicates_missing_and_nan():
 q,h=fixture()
 for bad in [pd.concat([q,q.iloc[:1]],ignore_index=True),q.drop(columns='f1'),q.assign(f1=np.nan),q.assign(rv=1.),q.assign(F=0.)]:
  with pytest.raises((AssertionError,KeyError)):a.predict(bad,h)
 with pytest.raises(AssertionError):a.predict(q,pd.concat([h,h.iloc[:1]],ignore_index=True))


def test_typical_uses_all_rows_and_market_unweighted():
 h=pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2018-01-02')+pd.Timedelta(days=i),tp=pd.Timestamp('2018-02-01')+pd.Timedelta(days=i),F=2.,G=g,rv=2.,f1=f,g1=2.,f5=2.,g5=2.) for i,(t,g,f) in enumerate([('A',1.,.5),('A',4.,2.),('B',2.,2.)])]);q=pd.DataFrame([dict(ticker='A',date=pd.Timestamp('2018-04-02'),F=2.,G=1.,f1=2.,g1=2.,f5=2.,g5=2.)])[a.QCOL];h.loc[1,'f5']=8.;p=a.predict(q,h)
 with localcontext() as ctx:
  ctx.prec=70;ln2=Decimal(2).ln();expected=(ln2+17*ln2/3)/19
 assert abs(p.dbar.iloc[0]-float(expected))<1e-15 and p.Ni.iloc[0]==2
 assert abs(p.ubar.iloc[0]-float(expected))<1e-15


def test_future_queries_not_required():
 q,h=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);p=a.predict(q,h);pd.testing.assert_frame_equal(p,a.predict(q,h.loc[h.date.lt(q.date.min())]),check_exact=True)

def test_individual_calendars_zero_rv_and_required_quotes_before_mask():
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


def test_narrow_actual_bounds_and_zero_typical_share():
 e=np.spacing(1.);row=pd.Series(dict(F=1.,G=1.,f1=1.-e,g1=1.+e,f5=1.,g5=1.));p=a.rules(row,Fraction(1),Decimal(0),Decimal(0));assert p['down'] and p['up'] and p['v0']==0 and p['a0']==.5 and p['v1']>0 and p['d']>0 and p['u']>0
 for c in a.RULES:assert p[c]==1.
