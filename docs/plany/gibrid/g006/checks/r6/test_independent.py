from pathlib import Path
from fractions import Fraction
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
import pytest
import independent as a
HERE=Path(__file__).resolve().parent

def fixture():
 q=pd.read_csv(HERE.parent/'r3/SYNTHETIC_QUERY.csv',parse_dates=['date'],float_precision='round_trip')[a.QCOL];h=pd.read_csv(HERE.parent/'r3/SYNTHETIC_HISTORY.csv',parse_dates=['date','tp'],float_precision='round_trip');return q,h,sorted(q.ticker.unique())
def same(x,y):
 assert list(x.columns)==list(y.columns) and len(x)==len(y)
 for c in x:
  if c in a.RULES+['raw_'+v for v in a.RULES]+['a','lower','upper']:
   assert all(abs(v-w)<Decimal('1e-80') for v,w in zip(x[c],y[c]))
  else:np.testing.assert_array_equal(x[c],y[c])

def test_Newton_unit_and_separable_tables():
 weights=[[i+s+17 for s in range(3)] for i in range(17)];h=[[Fraction(1) for s in range(3)] for i in range(17)];b,res,it=a.solve(weights,h);assert all(x==1 for row in b for x in row) and res==0
 h=[[Fraction(i+1,17)*Fraction(s+1,2) for s in range(3)] for i in range(17)];b,res,it=a.solve(weights,h);assert res<=a.TOL
 with localcontext() as ctx:
  ctx.prec=110
  assert max(abs(b[i][s]-a.dec(h[i][s])) for i in range(17) for s in range(3))<Decimal('1e-80')

def test_Newton_interaction_and_heavy_name():
 w=[[17 for s in range(3)] for i in range(17)];w[0]=[1000000,17,1000000];h=[[Fraction(1) for s in range(3)] for i in range(17)];h[0]=[Fraction(4),Fraction(1,4),Fraction(1)];h[1]=[Fraction(1,4),Fraction(4),Fraction(1)];b,res,it=a.solve(w,h);assert res<=a.TOL and any(abs(b[i][s]-a.dec(h[i][s]))>Decimal('.01') for i in range(2) for s in range(3))


def test_rectangle_definition():
 n=[[0]*3 for _ in range(17)];n[0][0]=n[0][1]=n[1][0]=n[1][1]=1
 assert all(a.rectangle(n,i,s) for i in [0,1] for s in [0,1]);assert not a.rectangle(n,2,0) and not a.rectangle(n,0,2)
 n[1][1]=0;assert not a.rectangle(n,0,0)


def test_empty_history_equal_forecasts_and_missing_column_support():
 q,h,names=fixture();p=a.predict(q,h.iloc[:0],names);assert p.n_is.eq(0).all() and not p.rectangle.any()
 for c in a.RULES+['raw_'+v for v in a.RULES]:assert all(x==Decimal.from_float(y) for x,y in zip(p[c],q.F))
 q.F=q.G=1.;h.F=1.;h.G=2.;p,cells,checks=a.predict(q,h,names,True);assert p.s.eq(0).all() and p.n_is.eq(0).all() and not p.rectangle.any();assert all(x>0 for c in a.RULES for x in p[c]);assert cells.loc[cells.s.ne(-1),'H'].eq(1).all();assert cells.loc[cells.s.ne(-1),'BA'].ne(1).any()


def test_maturity_boundary_cut_and_substitution():
 q,h,names=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);p=a.predict(q,h,names);cut=h.loc[h.date.lt('2018-04-01')&h.tp.lt('2018-04-01')];same(p,a.predict(q,cut,names));h.loc[h.tp.ge('2018-04-01'),'rv']=1e10;same(p,a.predict(q,h,names))


def test_current_query_only_two_forecasts_and_no_future_query_dependency():
 q,h,names=fixture()
 with pytest.raises(AssertionError):a.predict(q.assign(f1=.1),h,names)
 with pytest.raises(AssertionError):a.predict(q.assign(rv=1.),h,names)
 q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);same(a.predict(q,h,names),a.predict(q,h.loc[h.date.lt(q.date.min())],names))


def test_scale_and_permutations():
 q,h,names=fixture();p=a.predict(q,h,names);q1=q.copy();h1=h.copy();q1[['F','G']]*=16.;h1[a.r5.NAMES+['rv']]*=16.;got=a.predict(q1,h1,names)
 with localcontext() as ctx:
  ctx.prec=110
  for c in a.RULES+['raw_'+v for v in a.RULES]+['lower','upper']:assert all(abs(x*16-y)<Decimal('1e-80') for x,y in zip(p[c],got[c]))
 for c in ['s','n_is','rectangle']:np.testing.assert_array_equal(p[c],got[c])
 other=a.predict(q.sample(frac=1,random_state=8),h.sample(frac=1,random_state=9),names[::-1]).sort_values(['ticker','date']).reset_index(drop=True);same(p.sort_values(['ticker','date']).reset_index(drop=True),other)


def test_repeats_R5_and_no_private_query_state():
 q,h,names=fixture();p=a.predict(q,h,names);oldq=pd.read_csv(HERE.parent/'r3/SYNTHETIC_QUERY.csv',parse_dates=['date'],float_precision='round_trip');old=a.r5.predict(oldq,h,names)
 for c,d in [('C','A_C'),('H','A_M')]:np.testing.assert_allclose([float(x) for x in p[c]],old[d],rtol=1e-12,atol=0)
 h['rv1']=0.;h['rv5']=1e20;same(p,a.predict(q,h,names))


def test_invalid_roster_duplicate_nonfinite_or_missing_forecast():
 q,h,names=fixture()
 for bad in [q.assign(F=np.nan),q.assign(G=0.),pd.concat([q,q.iloc[:1]],ignore_index=True)]:
  with pytest.raises(AssertionError):a.predict(bad,h,names)
 with pytest.raises(AssertionError):a.predict(q,h,names[:-1])
 with pytest.raises(AssertionError):a.predict(q,pd.concat([h,h.iloc[:1]],ignore_index=True),names)


def test_loss_path_and_projection_identities():
 q,h,names=fixture();p=a.predict(q,h,names)
 with localcontext() as ctx:
  ctx.prec=100
  for i,r in p.iterrows():
   y=Decimal(i%9+1)/7
   def loss(f):v=y/f;return v-1-v.ln()
   projected={c:loss(r[c]) for c in a.RULES};raw={c:loss(r['raw_'+c]) for c in a.RULES};clip={c:raw[c]-projected[c] for c in a.RULES}
   for values in [projected,raw,clip]:assert abs((values['C']-values['S'])+(values['S']-values['H'])-(values['C']-values['H']))<Decimal('1e-80')
   for left,right in [('C','S'),('C','I'),('BA','H')]:assert abs((raw[left]-raw[right])-(projected[left]-projected[right])-(clip[left]-clip[right]))<Decimal('1e-80')

def test_calendar_keeps_zeros_and_quotes_do_not_depend_on_short_facts():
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

def test_integer_and_nullable_csv_serialization_without_truncation():
 import io
 from audit_val import read_decimal
 p=read_decimal(io.StringIO('group,rectangle_quarters\nS,\nH,1.0\n'),['group'],['rectangle_quarters']);assert pd.isna(p.rectangle_quarters.iloc[0]) and p.rectangle_quarters.iloc[1]==1
 with pytest.raises(AssertionError):read_decimal(io.StringIO('n\n1.5\n'),[],['n'])
