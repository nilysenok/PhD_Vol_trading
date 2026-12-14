from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
import independent as a

def fixture():
 rows=[]
 for j,date in enumerate(pd.to_datetime(['2018-01-15','2018-02-15','2018-03-20','2018-04-02','2018-05-02','2018-07-02','2018-10-02'])):
  for i in range(17):
   g=[.5,1.,1.5][(i+j)%3];rv=.5+.25*((2*i+j)%7);tp=date+pd.Timedelta(days=1+i%4)
   if j==2:tp=pd.Timestamp('2018-04-01') if i%2 else pd.Timestamp('2018-03-31')
   rows.append(dict(ticker=f'S{i:02}',date=date,tp=tp,rv=rv,f=1.,g=g))
 p=pd.DataFrame(rows);return p.loc[p.date.ge('2018-04-01')].reset_index(drop=True),p

def test_exact_identity_and_equal_forecasts():
 with localcontext() as c:
  c.prec=60;z,cc,one,d=a.exact_row(1.,1.5,2.);D=Decimal;direct=(D(2)-D(2).ln()-1)-(D(2)/D('1.5')-(D(2)/D('1.5')).ln()-1);assert abs(d-direct)<D('1e-58');assert d>0
 q,h=fixture();q.f=q.g;out=a.predict(q,h);assert (out[['d','da','db','dc','ua','ub','uc']]==0).all().all()


def test_T_global_personal_prior_and_empty_own():
 with localcontext() as c:
  c.prec=60;v=[Decimal(2),Decimal(4)];m=[True,True];names=['A','B'];g=Decimal(23)/19
  assert a.estimate(v,m,names,'C',Decimal(1))==g;assert a.estimate(v,m,names,'A',Decimal(1))==(2+17*g)/18;assert a.estimate(v,[False,False],names,'A',Decimal(1))==1


def test_cold_direction_and_zero_branch_masses():
 q,h=fixture();out=a.predict(q,h.iloc[:0]);assert not out[['ua','ub','uc']].to_numpy().any();assert out.za.eq(1).all() and out.zb.eq(1).all() and out.prob.eq(.5).all()
 h.rv=2.;out=a.predict(q,h);assert np.isfinite(out[['za','zb','prob','da','db','dc']]).all().all();assert (out.prob.between(0,1)).all()
 h.rv=.5;out=a.predict(q,h);assert out.za.gt(0).all() and out.zb.gt(0).all()


def test_strict_quarter_maturity_and_fixed_queries_future_tp():
 q,h=fixture();q=q.loc[q.date.lt('2018-07-01')].copy();want=a.predict(q,h);changed=h.copy();changed.loc[changed.tp.ge('2018-04-01'),'rv']=1e10;removed=h.loc[h.tp.lt('2018-04-01')]
 cols=['prob','za','zb','da','db','dc','ua','ub','uc','wa','wb','wc']
 for p in (changed,removed):pd.testing.assert_frame_equal(want[cols],a.predict(q,p)[cols],check_exact=True)
 # Different targets of one origin cross tau separately; query outcome date never filters it out.
 assert len(want)==len(q) and (want.tp.ge('2018-04-01')).all()


def test_query_outcome_does_not_change_action():
 q,h=fixture();want=a.predict(q,h);other=q.copy();other.rv=1e12;got=a.predict(other,h);pd.testing.assert_frame_equal(want[['prob','za','zb','da','db','dc','ua','ub','uc']],got[['prob','za','zb','da','db','dc','ua','ub','uc']],check_exact=True)


def test_row_order_and_common_scaling():
 q,h=fixture();want=a.predict(q,h).sort_values(['ticker','date']).reset_index(drop=True);got=a.predict(q.sample(frac=1,random_state=8),h.sample(frac=1,random_state=9)).sort_values(['ticker','date']).reset_index(drop=True)
 pd.testing.assert_frame_equal(want,got,check_exact=True)
 q=q.copy();h=h.copy();q[['f','g','rv']]*=16;h[['f','g','rv']]*=16;got=a.predict(q,h).sort_values(['ticker','date']).reset_index(drop=True)
 for col in ['z','d','prob','za','zb','da','db','dc','ua','ub','uc']:np.testing.assert_array_equal(want[col],got[col])


def test_constant_series_no_switch_and_zero_loss():
 q,h=fixture();q[['f','g','rv']]=1.;h[['f','g','rv']]=1.;out=a.predict(q,h);assert not out[['ua','ub','uc']].to_numpy().any();s,c=a.aggregates(out,22);assert s[['K14','K11','score','oracle','gain','reserve']].eq(0).all().all();assert s.used.isna().all()


def test_M17_and_quarter_weights_cost_accounting():
 q,h=fixture();out=a.predict(q,h);s,c=a.aggregates(out,22);assert len(s)==12 and len(c)==20
 for row in s.itertuples():assert abs(row.gain-(row.reserve-row.missed_cost-row.false_cost))<1e-10
 assert abs(a.weights(out).sum()-1)<1e-14
 for _,p in out.groupby('quarter'):assert abs(a.weights(p).sum()-1)<1e-14


def test_precision_near_equal_forecasts_without_tolerance_on_action():
 with localcontext() as c:
  c.prec=60;z,cc,one,d=a.exact_row(1.,np.nextafter(1.,2.),1.);assert d<0 and abs(d)<Decimal('1e-30')
 q,h=fixture();q.f=1.;q.g=np.nextafter(1.,2.);h.f=1.;h.g=np.nextafter(1.,2.);h.rv=1.;out=a.predict(q,h);assert not out[['ua','ub','uc']].to_numpy().any();assert out[['da','db','dc']].le(0).all().all()

def test_calibration_exact_edges_right_interval_and_one_included():
 q,h=fixture();out=a.predict(q,h);out['prob']=np.resize(np.array([0.,.2,.4,.6,.8,1.]),len(out));s,cal=a.aggregates(out,22);allrows=cal.loc[cal.period.eq('all')].set_index('bin')
 for b,value in enumerate([0.,.2,.4,.6]):assert allrows.loc[b,'n']==int(out.prob.eq(value).sum())
 assert allrows.loc[4,'n']==int(out.prob.isin([.8,1.]).sum());assert abs(allrows.mass.sum()-1)<1e-14
