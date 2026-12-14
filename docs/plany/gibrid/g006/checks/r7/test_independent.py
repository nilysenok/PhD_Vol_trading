from pathlib import Path
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
import pytest
import independent as a
HERE=Path(__file__).resolve().parent

def fixture():
 names=[f'S{i:02}' for i in range(17)];rows=[]
 for j,tp in enumerate(pd.to_datetime(['2018-02-15','2018-02-28','2018-03-30','2018-04-01','2018-05-31','2018-06-29','2018-08-31','2018-09-28'])):
  for i,ticker in enumerate(names):
   F=[1.,1.25,1.5][i%3];G=[.75,1.,1.5][(i+j)%3];z=(.5+.125*i)*(1+.25*(j%3));z*=8 if (j==1 and i==0) else (4 if j==6 else 1);rows.append(dict(ticker=ticker,date=tp-pd.Timedelta(days=30+i%3),tp=tp,rv=F*z,F=F,G=G,f1=.5+.125*(i%4),g1=.75,g5=1.,f5=1.))
 for j,tp in enumerate(pd.to_datetime(['2018-03-15','2018-08-15'])):
  for i,ticker in enumerate(names[:-1]):rows.append(dict(ticker=ticker,date=tp-pd.Timedelta(days=25),tp=tp,rv=.5+.125*i,F=1.,G=1.25,f1=.5,g1=.5,f5=.75,g5=.75))
 h=pd.DataFrame(rows);q=pd.DataFrame([dict(ticker=t,date=d,F=[1.,1.25,1.5][i%3],G=[.75,1.,1.5][(i+j)%3]) for j,d in enumerate(pd.to_datetime(['2018-04-02','2018-05-02','2018-07-02','2018-10-02'])) for i,t in enumerate(names)]);return q[a.QCOL],h,names

def same(x,y):
 x=x.sort_values(['date','ticker','anchor']).reset_index(drop=True);y=y.sort_values(['date','ticker','anchor']).reset_index(drop=True);assert list(x.columns)==list(y.columns)
 for c in x:
  if c in ['a','lower','upper']+[f'{scale}_{rule}' for scale in ['raw','clip'] for rule in a.RULES]:assert all(abs(v-w)<Decimal('1e-70')*max(1,abs(v)) for v,w in zip(x[c],y[c]))
  else:np.testing.assert_array_equal(x[c],y[c])

def test_full_target_groups_different_origins_and_incomplete_retained():
 q,h,names=fixture();p,cells,stats,checks,coverage=a.predict(q,h,names,True);assert len(p)==2*len(q);assert coverage.loc[~coverage.complete,'n'].eq(16).all();assert set(coverage.loc[coverage.complete,'n'])=={17};assert set(r['T'] for r in checks if r['quarter']==2)=={3};assert set(r['T'] for r in checks if r['quarter']==3)=={6};assert set(r['T'] for r in checks if r['quarter']==4)=={8};assert h.groupby('tp').date.nunique().max()>1
 assert all(Decimal(r['residual'])<=a.TOL and abs(Decimal(r['sum_theta']))<Decimal('1e-62') for r in checks)


def test_physical_cut_strict_tp_boundary_future_substitution():
 q,h,names=fixture();q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);p=a.predict(q,h,names);cut=h.loc[h.date.lt('2018-04-01')&h.tp.lt('2018-04-01')];same(p,a.predict(q,cut,names));h.loc[h.tp.ge('2018-04-01'),'rv']=1e10;same(p,a.predict(q,h,names));assert h.tp.eq('2018-04-01').any()


def test_empty_and_no_complete_group_support():
 q,h,names=fixture();p,cells,stats,checks,coverage=a.predict(q,h.iloc[:0],names,True);assert all(r['T']==0 for r in checks)
 for anchor in a.ANCHORS:
  block=p.loc[p.anchor.eq(anchor)];base=block.F if anchor=='K14' else block.G
  for rule in a.RULES:assert all(x==Decimal.from_float(y) for x,y in zip(block['raw_'+rule],base))
 h=h.loc[h.ticker.ne(names[-1])];p,cells,stats,checks,cov=a.predict(q,h,names,True);assert all(r['T']==0 for r in checks);assert cells.loc[cells.rule.isin(['A','B','C']),'theta'].eq(0).all()


def test_theta_A_invariant_common_date_scaling_V_changes():
 q,h,names=fixture();t=h.loc[h.date.lt('2018-04-01')&h.tp.lt('2018-04-01')].copy();b,a0,cells,stats,checks,cov=a.fit(t,names,'K14');changed=t.copy();changed.loc[changed.tp.eq('2018-02-28'),'rv']*=16.;b2,a0,cells2,stats2,checks2,cov2=a.fit(changed,names,'K14');x=pd.DataFrame(cells).query("rule=='A'").theta;y=pd.DataFrame(cells2).query("rule=='A'").theta;assert all(abs(v-w)<Decimal('1e-70') for v,w in zip(x,y));assert b['V'][names[0]]!=b2['V'][names[0]]


def test_pair_identities_constant_size_external_market_and_individual_jump():
 names=[f'S{i:02}' for i in range(17)];rows=[]
 for j,tp in enumerate(pd.to_datetime(['2018-02-15','2018-03-15'])):
  for i,t in enumerate(names):rows.append(dict(ticker=t,date=tp-pd.Timedelta(days=25),tp=tp,rv=1. if i else (1. if j==0 else 8.),F=1.,G=1.,f1=1.,g1=1.,f5=1.,g5=1.))
 h=pd.DataFrame(rows);b,a0,cells,stats,checks,cov=a.fit(h,names,'K14');p=pd.DataFrame(stats);pair=p.loc[p.i.eq(names[0])&p.j.eq(names[1])].set_index('rule');assert abs(pair.loc['A','q']-pair.loc['C','q'])<Decimal('1e-70');assert abs(pair.loc['B','q']-pair.loc['A','q'])>Decimal('.01');assert pair.loc['A','ess']==2 and pair.loc['B','ess']<2
 h.loc[h.ticker.eq(names[0])&h.tp.eq('2018-03-15'),'rv']=1.5;h.loc[h.ticker.eq(names[1])&h.tp.eq('2018-03-15'),'rv']=.5;b,a0,cells,stats,checks,cov=a.fit(h,names,'K14');p=pd.DataFrame(stats);pair=p.loc[p.i.eq(names[0])&p.j.eq(names[1])].set_index('rule');assert abs(pair.loc['A','q']-pair.loc['B','q'])<Decimal('1e-70')


def test_identical_z_equal_anchors_and_normalizations():
 q,h,names=fixture();h['rv']=h.F;h.G=h.F;q.G=q.F;p,cells,stats,checks,cov=a.predict(q,h,names,True);pair=cells.loc[cells.rule.isin(['A','B','C'])];assert pair.theta.eq(0).all();assert pair.b.eq(1).all()
 for r in checks:assert abs(Decimal(r['sum_theta']))<=Decimal('1e-62')
 with localcontext() as ctx:
  ctx.prec=a.PREC
  for (quarter,anchor,rule),g in cells.groupby(['quarter','anchor','rule']):
   if rule in ['N','A','B','C']:
    V=cells.loc[cells.quarter.eq(quarter)&cells.anchor.eq(anchor)&cells.rule.eq('V'),'b'].iloc[0];assert abs(sum(g.b,Decimal(0))/17-V)<Decimal('1e-55')*max(1,abs(V))


def test_assignments_permutation_and_units():
 q,h,names=fixture();p,cells,stats,checks,cov=a.predict(q,h,names,True)
 for (quarter,anchor),g in cells.groupby(['quarter','anchor']):
  own=g.loc[g.rule.eq('A')].set_index('ticker').b
  for k in range(1,17):
   shifted=g.loc[g.rule.eq(f'X{k:02}')].set_index('ticker').b;assert all(shifted[t]==own[names[(i+k)%17]] for i,t in enumerate(names))
 other=a.predict(q.sample(frac=1,random_state=8),h.sample(frac=1,random_state=9),names[::-1]);same(p,other)
 q1=q.copy();h1=h.copy();q1[['F','G']]*=16.;h1[a.r5.NAMES+['rv']]*=16.;got=a.predict(q1,h1,names)
 with localcontext() as ctx:
  ctx.prec=a.PREC
  for col in [f'{s}_{r}' for s in ['raw','clip'] for r in a.RULES]:assert all(abs(x*16-y)<Decimal('1e-70')*max(1,abs(y)) for x,y in zip(p[col],got[col]))


def test_current_query_forbids_facts_short_values_and_no_future_query_dependence():
 q,h,names=fixture()
 for bad in [q.assign(rv=1.),q.assign(tp=q.date),q.assign(f1=.1)]:
  with pytest.raises(AssertionError):a.predict(bad,h,names)
 q=q.loc[q.date.lt('2018-07-01')].reset_index(drop=True);same(a.predict(q,h,names),a.predict(q,h.loc[h.date.lt(q.date.min())],names))


def test_invalid_sources_and_extreme_ratios():
 q,h,names=fixture()
 with pytest.raises(AssertionError):a.predict(q.assign(F=0.),h,names)
 with pytest.raises(AssertionError):a.predict(q.assign(G=np.nan),h,names)
 with pytest.raises(AssertionError):a.predict(q,pd.concat([h,h.iloc[:1]],ignore_index=True),names)
 h=h.loc[h.tp.isin(pd.to_datetime(['2018-02-15','2018-02-28']))].copy();h.loc[h.ticker.eq(names[0]),'rv']=1e80;h.loc[h.ticker.ne(names[0]),'rv']=1e-80;p,cells,stats,checks,cov=a.predict(q.iloc[:17],h,names,True);assert all(Decimal(r['residual'])<=a.TOL for r in checks);assert all(x>0 for x in stats.q)

def test_day_within_identity_only_on_weighted_date_and_resliced_mean():
 from decomposition import parts
 p=pd.DataFrame(dict(rv=[1.,9.],tp=pd.to_datetime(['2018-05-01','2018-05-01'])));w=[Decimal('.5')]*2;d=parts(p,{'f':[Decimal(1)]*2},w)['f']
 with localcontext() as ctx:
  ctx.prec=120;assert abs(sum((w[i]*(d['total'][i]-d['day'][i]-d['within'][i]) for i in range(2)),Decimal(0)))<Decimal('1e-55');assert abs(d['total'][0]-d['day'][0]-d['within'][0])>Decimal('.1')
 one=parts(p.iloc[:1],{'f':[Decimal(1)]},[Decimal(1)])['f'];assert one['day'][0]==0 and d['day'][0]>0


def test_mean_control_averages_already_decomposed_losses():
 from decomposition import parts,add_mean,ell
 p=pd.DataFrame(dict(rv=[2.,9.],tp=pd.to_datetime(['2018-05-01','2018-05-01'])));d=parts(p,{'a':[Decimal(1)]*2,'b':[Decimal(3)]*2},[Decimal('.5')]*2);add_mean(d,['a','b'])
 with localcontext() as ctx:
  ctx.prec=120
  assert d['Xmean']['total'][0]==(d['a']['total'][0]+d['b']['total'][0])/2;assert abs(d['Xmean']['total'][0]-ell(Decimal(2)/2))>Decimal('.01')

def test_covariance_identities_and_external_weight_not_ratio_of_pair_means():
 with localcontext() as ctx:
  ctx.prec=120;zi=[Decimal(1),Decimal(3),Decimal(7)];zj=[Decimal(4),Decimal(2),Decimal(1)];p=[x/(x+y) for x,y in zip(zi,zj)];w=[(x+y)/2 for x,y in zip(zi,zj)];e=[Decimal(3),Decimal(1),Decimal(7)]
  for weight in [w,e]:
   meanp=sum(p)/3;meanw=sum(weight)/3;cov=sum((x*y for x,y in zip(p,weight)))/3-meanp*meanw;weighted=sum((x*y for x,y in zip(p,weight)))/sum(weight);assert abs(weighted-meanp-cov/meanw)<Decimal('1e-55')
  ratio=sum(zi)/(sum(zi)+sum(zj));assert abs(sum((x*y for x,y in zip(p,w)))/sum(w)-ratio)<Decimal('1e-55');assert abs(sum((x*y for x,y in zip(p,e)))/sum(e)-ratio)>Decimal('.01')


def test_unequal_common_shock_loadings_change_external_weighted_pair():
 names=[f'S{i:02}' for i in range(17)];rows=[]
 for shock,tp in zip([0.,1.,10.],pd.to_datetime(['2018-02-01','2018-02-15','2018-03-15'])):
  for i,t in enumerate(names):rows.append(dict(ticker=t,date=tp-pd.Timedelta(days=25),tp=tp,rv=1.+i/16*shock,F=1.,G=1.,f1=1.,g1=1.,f5=1.,g5=1.))
 b,a0,cells,stats,checks,cov=a.fit(pd.DataFrame(rows),names,'K14');p=pd.DataFrame(stats);pair=p.loc[p.i.eq(names[0])&p.j.eq(names[1])].set_index('rule');assert abs(pair.loc['C','q']-pair.loc['A','q'])>Decimal('.001');assert all(Decimal(c['residual'])<=a.TOL for c in checks)


def test_personal_calendar_zeros_and_short_quotes_before_fact_filter():
 calendar=pd.DataFrame([dict(ticker=t,date=pd.Timestamp('2018-01-01')+pd.Timedelta(days=j),rv=0. if j in [9,24] else float(j+1)) for t in ['A','B'] for j in range(40) if not(t=='B' and j==2)]);raw={}
 for h in (1,5,22):
  rows=[]
  for paper,g in calendar.groupby('ticker'):
   for pos in range(len(g)-h):rows.append(dict(ticker=paper,date=g.date.iloc[pos],tp=g.date.iloc[pos+h],rv=g.rv.iloc[pos+h],f=1.+h/100))
  p=pd.DataFrame(rows).sort_values(['ticker','date']).reset_index(drop=True);raw[h]=(p,p.copy())
 a.r3.check_calendar(raw,calendar);q,facts=a.r3.join_quotes(raw)
 with pytest.raises(AssertionError):a.r3.check_calendar(raw,calendar.loc[calendar.rv.gt(0)])
 modified={h:(x.copy(),y.copy()) for h,(x,y) in raw.items()}
 for h in (1,5):
  for p in modified[h]:p.rv=0.
 pd.testing.assert_frame_equal(q,a.r3.join_quotes(modified)[0],check_exact=True)
