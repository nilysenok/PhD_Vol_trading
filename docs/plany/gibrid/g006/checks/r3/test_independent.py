from fractions import Fraction
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
import pytest
import independent as a

def fixture():
 rows=[]
 for j,date in enumerate(pd.to_datetime(['2018-01-15','2018-02-15','2018-03-20','2018-04-02','2018-05-02','2018-07-02','2018-10-02'])):
  for i in range(17):
   tp=date+pd.Timedelta(days=22+i%4)
   if j==2:tp=pd.Timestamp('2018-04-01') if i%2 else pd.Timestamp('2018-03-31')
   rows.append(dict(ticker=f'S{i:02}',date=date,tp=tp,rv=.5+.25*((2*i+j)%7),F=1.,G=[.75,1.,1.5][(i+j)%3],f1=[.5,1.,1.5,2.][(i+2*j)%4],g1=[.75,1.,1.25][(i+j)%3],f5=[.75,1.,1.25,1.5][(2*i+j)%4],g5=[.5,1.,2.][(i+2*j)%3]))
 history=pd.DataFrame(rows);selected=history.loc[history.date.ge('2018-04-01')].copy().reset_index(drop=True);return selected[a.QCOL],history,selected[['ticker','date','tp','rv']]

def near_fixture():
 eps=np.spacing(1.);history=pd.DataFrame([dict(ticker='A',date=pd.Timestamp(date),tp=pd.Timestamp(date)+pd.Timedelta(days=1),rv=rv,F=F,G=F,f1=1.,g1=1.,f5=1.,g5=1.) for date,F,rv in [('2018-01-15',1+eps,1+2*eps),('2018-02-15',1-eps,1-2*eps)]])
 query=pd.DataFrame([dict(ticker='A',date=pd.Timestamp('2018-04-02'),F=1.,G=1.,f1=1-eps,g1=1.,f5=1.,g5=1.)]);return query[a.QCOL],history

def test_exact_products_differ_when_float_products_tie():
 eps=np.spacing(1.);q,h,f=fixture();row=q.iloc[0].copy();row.f1=row.g1=1+eps;row.f5=1+2*eps;row.g5=1.;assert row.f1*row.g1==row.f5*row.g5;assert a.states(row)[1]==1
 row.f1=row.g1=1e200;row.f5=1e200;row.g5=5e199;assert a.states(row)[1]==1


def test_fraction_ratio_before_rounding_and_projection_change():
 q,h=near_fixture();p=a.predict(q,h);assert p.change0.iloc[0] and not p.change1.iloc[0];assert p.P00.iloc[0]==p.P01.iloc[0]==1.;assert p.s.iloc[0]==0 and p.u.iloc[0]==0
 # Quotients rounded before Fraction would sum to2 and lose the change flag.
 assert float(h.rv.iloc[0]/h.F.iloc[0])+float(h.rv.iloc[1]/h.F.iloc[1])==2.
 assert sum((a.frac(row.rv)/a.frac(row.F) for row in h.itertuples()),Fraction(0))<2


def test_query_forbids_facts_and_zero_parent_child_groups():
 q,h,f=fixture()
 with pytest.raises(AssertionError):a.predict(q.assign(rv=1.),h)
 p=a.predict(q,h.iloc[:0]);assert p[['N0','n0','N1','n1','u']].eq(0).all().all();assert (p.m0==q.F).all() and (p.m1==q.F).all() and (p.mstar==q.F).all();assert (p.D0==q.F).all()


def test_parent_child_projection_with_unchanged_state():
 q,h,f=fixture();h['f1']=h['g1']=h['f5']=h['g5']=1.;q=q.copy();q[['f1','g1','f5','g5']]=1.;p=a.predict(q,h);np.testing.assert_array_equal(p.N0,p.N1);np.testing.assert_array_equal(p.n0,p.n1);np.testing.assert_array_equal(p.m0,p.m1);np.testing.assert_array_equal(p.m0,p.mstar);np.testing.assert_array_equal(p.P00,p.W0)


def test_physical_cut_future_mutation_and_boundary_maturity():
 q,h,f=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);want=a.predict(q,h);changed=h.copy();changed.loc[changed.tp.ge('2018-04-01'),'rv']=1e10
 for other in (changed,h.loc[h.tp.lt('2018-04-01')]):pd.testing.assert_frame_equal(a.predict(q,other),want,check_exact=True)
 assert len(want)==len(q)


def test_short_facts_unused_future_forecasts_and_row_order():
 q,h,f=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);want=a.predict(q,h);other=h.assign(rv1=0.,rv5=1e30,tp1=pd.Timestamp('2099-01-01'),tp5=pd.Timestamp('1900-01-01'));pd.testing.assert_frame_equal(a.predict(q,other),want,check_exact=True)
 shuffled=a.predict(q.sample(frac=1,random_state=5),h.sample(frac=1,random_state=6)).sort_values(['ticker','date']).reset_index(drop=True);pd.testing.assert_frame_equal(shuffled,want.sort_values(['ticker','date']).reset_index(drop=True),check_exact=True)
 cut=q.date.min();prior=h.loc[h.date<cut];pd.testing.assert_frame_equal(a.predict(q,prior),want,check_exact=True)


def test_scale_power_two_and_collapsed_intervals():
 q,h,f=fixture();want=a.predict(q,h);q=q.copy();h=h.copy();q[a.NAMES]*=16.;h[a.NAMES+['rv']]*=16.;got=a.predict(q,h)
 for c in ['s','a','N0','N1','n0','n1','u','upper','lower','either','change0','change1']:np.testing.assert_array_equal(want[c],got[c])
 for c in ['m0','m1','mstar','P00','P01','P10','P11','W0','W1','D0']:np.testing.assert_array_equal(want[c]*16,got[c])
 q,h,f=fixture();q[a.NAMES]=1.;h[a.NAMES]=1.;h.rv=1.;p=a.predict(q,h);assert p[['upper','lower','either','change0','change1','u']].eq(0).all().all();assert p[['m0','m1','mstar','P00','P01','P10','P11','W0','W1','D0']].eq(1).all().all()


def raw_fixture():
 calendar=pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2018-01-01')+pd.Timedelta(days=j),rv=float(j+1)) for t in ['A','B'] for j in range(40) if not(t=='B' and j==2)]);raw={}
 for h in (1,5,22):
  rows=[]
  for paper,g in calendar.groupby('ticker'):
   for pos in range(len(g)-h):rows.append(dict(ticker=paper,date=g.date.iloc[pos],tp=g.date.iloc[pos+h],rv=g.rv.iloc[pos+h],f=1.+h/100))
  p=pd.DataFrame(rows).sort_values(['ticker','date']).reset_index(drop=True);raw[h]=(p,p.copy())
 return calendar,raw


def test_calendar_individual_zero_rows_and_missing_duplicate_quotes():
 cal,raw=raw_fixture();a.check_calendar(raw,cal);q,facts=a.join_quotes(raw);assert len(q)==len(raw[22][0]);assert all(c not in q for c in ['rv','tp'])
 modified={h:(x.copy(),y.copy()) for h,(x,y) in raw.items()}
 for h in (1,5):
  for p in modified[h]:p.rv=0.
 q2,f=a.join_quotes(modified);pd.testing.assert_frame_equal(q2,q,check_exact=True)
 missing={**raw,1:(raw[1][0].iloc[1:].copy(),raw[1][1].iloc[1:].copy())}
 with pytest.raises(AssertionError):a.join_quotes(missing)
 duplicate={**raw,5:(pd.concat([raw[5][0],raw[5][0].iloc[:1]],ignore_index=True),raw[5][1])}
 with pytest.raises(AssertionError):a.join_quotes(duplicate)


def test_D0_repeats_R2A_exact_actions():
 import importlib.util
 path=__import__('pathlib').Path(__file__).resolve().parents[1]/'r2/independent.py';s=importlib.util.spec_from_file_location('checked_r2',path);r2=importlib.util.module_from_spec(s);s.loader.exec_module(r2)
 q,h,f=fixture();p=a.predict(q,h);rq=q[['ticker','date','F','G']].rename(columns={'F':'f','G':'g'}).merge(f,on=['ticker','date'],validate='one_to_one');rh=h[['ticker','date','tp','rv','F','G']].rename(columns={'F':'f','G':'g'});old=r2.predict(rq,rh);np.testing.assert_array_equal(p.u,old.ua);np.testing.assert_array_equal(p.D0,old.wa)

def test_calendar_keeps_zero_sessions_and_short_zero_facts_do_not_drop_quotes():
 cal,raw=raw_fixture();cal.loc[cal.date.isin(pd.to_datetime(['2018-01-10','2018-01-25'])),'rv']=0.
 for h,pair in raw.items():
  lookup=cal.set_index(['ticker','date']).rv
  for p in pair:p['rv']=lookup.loc[pd.MultiIndex.from_frame(p[['ticker','tp']].rename(columns={'tp':'date'}))].to_numpy()
 a.check_calendar(raw,cal);q,facts=a.join_quotes(raw);assert len(q)==int(raw[22][0].rv.gt(0).sum());assert q.date.eq('2018-01-09').any()
 with pytest.raises(AssertionError):a.check_calendar(raw,cal.loc[cal.rv.gt(0)])


def test_control_reuses_unshrunk_parent_means_not_shrunk_T():
 q,h,f=fixture();q=q.iloc[:1].copy();q['F']=1.;q['G']=2.;q[['f1','g1','f5','g5']]=[1.,2.,1.,1.]
 h=h.loc[h.date.lt('2018-04-01')].copy();h['F']=1.;h['G']=2.;h['rv']=2.;h[['f1','g1','f5','g5']]=1.;h.loc[h.index[:3],['f1','g1']]=[1.,2.]
 p=a.predict(q,h);assert p.N1.iloc[0]<p.N0.iloc[0];assert p.m1.iloc[0]==p.mstar.iloc[0] and p.m1.iloc[0]<p.m0.iloc[0]

def test_exact_pairwise_sum_equals_original_linear_sum():
 from fractions import Fraction
 from independent import exactsum
 rng=np.random.default_rng(3018)
 values=[Fraction.from_float(float(v))/Fraction.from_float(float(w)) for v,w in zip(rng.uniform(.1,2.,257),rng.uniform(.1,2.,257))]
 assert exactsum(values)==sum(values,Fraction(0))
 assert exactsum([])==Fraction(0)
