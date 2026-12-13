"""Shared monthly roster, material native books and exactly one money path."""
import numpy as np
import pytest
import oracle48 as O
from runtime_fixtures48 import TICKERS,bars,market17
from adapter48 import module,source_frozen
@pytest.fixture
def G():return module('cel_grid48')
@pytest.fixture
def S():return module('cel_sel48')

def controlled_market(S,monkeypatch,places=3):
 mk=market17(220);state={t:(np.ones(220,bool),np.ones(220)) for t in TICKERS}
 S22=module('cel_sel22');S37=module('cel_sel37');S38=module('cel_sel38');ALLOC=module('cel_sel25')
 monkeypatch.setattr(S22,'states22',lambda mk,p,cache=None:state)
 def wp(mk,p,cache=None):
  assert p.name==O.C02 and p.o('top')==3 and p.wp_win==504 and p.wp_level_pct==50
  assert not getattr(p,'q48_kind','') and not getattr(p,'q47_kind','') and not getattr(p,'q46_kind','')
  return {}
 monkeypatch.setattr(S37,'wp_series',wp);monkeypatch.setattr(S38,'wp_values',lambda *a:np.ones(17))
 def scores(mk,p,f,unit_level=None):return np.arange(17,0,-1,dtype=float)
 monkeypatch.setattr(S,'scores48',scores);monkeypatch.setattr(ALLOC,'scores25',scores)
 monkeypatch.setattr(ALLOC.SEL4,'abs_flags',lambda *a:None);monkeypatch.setattr(ALLOC.SEL4,'abs_pass',lambda *a:np.ones(17,bool))
 def review(mk,p,cache=None):
  months=mk.cal['D'].astype('datetime64[M]');i=np.r_[0,np.flatnonzero(months[1:]!=months[:-1])+1]
  dates=mk.cal['D'][i];order=np.tile(np.arange(17),(len(i),1));ok=np.zeros(order.shape,bool);ok[:,:places]=True
  return dates,order,ok
 monkeypatch.setattr(S,'review48',review)
 return mk,state

@pytest.mark.parametrize('fam,x,y',[('G48A',1,0),('G48A',2,1),('G48B',10,3),('G48C',2,10)])
def test_shared_monthly_top3_union_not_six_native_affine(G,S,monkeypatch,fam,x,y):
 mk,_=controlled_market(S,monkeypatch);pt=G.make48(fam,x,y);out=S.book_grid48(mk,pt,{})
 assert len(out['books'])==len(out['held'])==len(out['reviews'])==2
 first,second=map(np.asarray,out['books']);native=np.asarray(out['native']);alpha=x/3 if fam=='G48A' else .5
 assert np.array_equal(native.view(np.uint64),O.affine(first,second,alpha).view(np.uint64))
 assert out['book_weights']==[1-alpha,alpha]
 for left,right in zip(out['reviews'][0],out['reviews'][1]):assert np.array_equal(left,right)
 assert all((np.abs(b)>0).sum(axis=1).max()<=3 for b in (first,second))
 assert ((np.abs(first)>0)|(np.abs(second)>0)).sum(axis=1).max()<=3
 assert (native.sum(axis=1)/17<=1+1e-9).all() and (native.max(axis=1)/17<=.5+1e-9).all()


def test_A_all_qualified_equal_native_is_exact_core_not_false_ulp_alpha(G,S,monkeypatch):
 mk,state=controlled_market(S,monkeypatch)
 for raw,mult in state.values():raw[:70]=False
 for a in (1,2):
  for mode in (0,1):
   out=S.book_grid48(mk,G.make48('G48A',a,mode),{});first,second=out['books']
   # Monotone own prices have downside0, qualifier at original phase may history-reject.
   # For actual equal cells, exact native equality is mandatory (no algebraic expand).
   equal=np.all(first==second,axis=1);active=equal&np.any(first!=0,axis=1)
   assert active.any() and np.array_equal(out['native'][active].view(np.uint64),first[active].view(np.uint64))


def test_book_stats_honest_one_live_stock_not_hardcoded_three(G,S,monkeypatch):
 mk,_=controlled_market(S,monkeypatch,places=1);RUN=module('cel_run48');R32=module('cel_run32')
 monkeypatch.setattr(R32,'point_stats32',lambda *a:(_ for _ in ()).throw(AssertionError('legacy single-book stat reached48')))
 p=G.make48('G48B',10,3);grid=S.book_grid48(mk,p,{})
 info=RUN.book_stats48(mk,p,{})
 union=((grid['books'][0]!=0)|(grid['books'][1]!=0)).sum(axis=1)
 assert union.max()==1
 assert info['book_count']==2 and info['maxn']==int(union.max()) and info['maxn']<=1
 assert info['maxn_by_book']==[int((b!=0).sum(axis=1).max()) for b in grid['books']]
 assert info['nominal_legacy_scale']==17/3 and info['shared_monthly_top3'] is True
 assert info['desired_weight_sum_max']<=1+1e-9 and info['actual_bar_weight_sum_max']<=1+1e-9


def test_positions_never_calls_money_before_native_composition(G,S,monkeypatch):
 mk,_=controlled_market(S,monkeypatch);M=module('cel_metr');calls=[]
 def forbidden(*a,**kw):calls.append(True);raise AssertionError('M before native aggregation')
 monkeypatch.setattr(M,'bar_series',forbidden)
 out=S.positions48(mk,G.make48('G48B',10,3),{})
 assert set(out)==set(TICKERS) and calls==[]


def test_source_money_once_net_fee_under_opposite_book_rotation():
 M=module('cel_metr');b=bars([100.,100.,100.,100.])
 n1=np.array([8.5,0,0,8.5]);n2=np.array([0,8.5,8.5,0]);total=O.affine(n1,n2,.5)
 got=M.bar_series(b,total);want=O.money(b.c,b.o,total)
 for k in ('pos','g_close','g_next','cost','entries'):np.testing.assert_allclose(got[k],want[k],rtol=0,atol=1e-12)
 assert got['cost'][2]==0 and got['cost'][1]>0
 bad=.5*M.bar_series(b,n1)['cost']+.5*M.bar_series(b,n2)['cost'];assert bad[2]>got['cost'][2]


def test_new_raw_MF_snapshot_not_seat_or_month():
 S12=module('cel_sel12');raw=np.array([0,1,1,1,0,1,1,0],bool);flag=np.array([1,0,1,1,1,1,0,0],bool)
 want=O.mf_snapshot(raw,flag);got=S12.entry_mult(raw,flag,.5)
 assert np.array_equal(got,want) and got[1:4].tolist()==[.5]*3


def test_one_aggregate_execution_no_double_lag_cm_xc_dividend():
 M=module('cel_metr');b=bars([100.,100.,90.,91.,92.],opening=[100.,100.,85.,90.,91.])
 b.div=np.array([0.,0.,8.7,0.,0.]);b.cm=np.array([1.,.5,1.,1.,1.]);b.xc=np.array([0.,1.,0.,0.,0.])
 n1=np.array([8.5,8.5,0,8.5,0]);n2=np.array([0,0,8.5,0,0]);s=O.affine(n1,n2,.5)
 want=O.money(b.c,b.o,s,b.div,b.cm,b.xc);got=M.bar_series(b,s)
 for k in ('pos','g_close','g_next','cost','entries'):np.testing.assert_allclose(got[k],want[k],rtol=0,atol=1e-12)
 assert got['pos'][0]==0 and got['pos'][1]>0


def test_A_cash_vs_rotate_actual_material_all_four_cells(G,S,monkeypatch):
 mk,state=controlled_market(S,monkeypatch)
 for raw,mult in state.values():raw[:70]=False
 # Qualifier sees60 prior positive returns only for first stock; the two others fall.
 for j,t in enumerate(TICKERS[:3]):
  close=(100+j)*np.exp((.001 if j==0 else -.001)*np.arange(220))
  b=bars(close)
  for tf in ('D','H4','H1'):mk.bars[tf][t]=b
  mk.ref['own'][t]=(b.days,b.c)
 held=np.array([[True]*3+[False]*14]);mult=np.ones((1,17));qualified=np.array([[True]+[False]*16])
 for a in (1,2):
  for mode in (0,1):
   out=S.book_grid48(mk,G.make48('G48A',a,mode),{});first,second=out['books']
   active=np.flatnonzero((first[:,:3]>0).all(axis=1));assert len(active)>0
   i=active[0];w1,w2,want=O.material(held,mult,held,qualified,a/3,bool(mode))
   assert np.array_equal(first[i].view(np.uint64),w1[0].view(np.uint64))
   assert np.array_equal(second[i].view(np.uint64),w2[0].view(np.uint64))
   assert np.array_equal(out['native'][i].view(np.uint64),want[0].view(np.uint64))


def test_A_exact_old_D60_half_boundary_and_no_currentD_lookahead(G,S,monkeypatch):
 from copy import deepcopy
 mk,state=controlled_market(S,monkeypatch)
 for raw,mult in state.values():raw[:61]=False
 rng=np.random.default_rng(4800)
 for _ in range(29):
  p=rng.uniform(.001,.05,30);rr=np.r_[p,-p];rng.shuffle(rr);close=100*np.exp(np.r_[0,np.cumsum(rr)])
 r=np.log(close[1:]/close[:-1]);assert O.downside(r,np.ones(60,bool))==.5
 tail=close[-1]*np.exp(.001*np.arange(1,160));full=np.r_[close,tail];assert len(full)==220
 b=bars(full)
 for tf in ('D','H4','H1'):mk.bars[tf][TICKERS[0]]=b
 mk.ref['own'][TICKERS[0]]=(b.days,b.c)
 changed=deepcopy(mk);bb=changed.bars['D'][TICKERS[0]]
 bb.c[61]*=.5;bb.o[61]=bb.c[61];bb.h[61]=bb.c[61]*1.01;bb.l[61]=bb.c[61]*.99
 pt=G.make48('G48A',1,0);base=S.book_grid48(mk,pt,{});future=S.book_grid48(changed,pt,{})
 first,second=base['books'];active=np.flatnonzero(first[:,0]>0);assert len(active)>0;i=active[0]
 assert second[i,0]==first[i,0]>0,'exact original half-boundary must qualify'
 assert future['books'][1][i,0]==second[i,0],'current unfinishedD must not change qualifier at originalt0'

@pytest.mark.parametrize('constant',[.1,1.1,123.45])
def test_exact_constant_SMA200_entry_gate_is_false(G,S,monkeypatch,constant):
 mk,_=controlled_market(S,monkeypatch)
 for t in TICKERS:
  b=bars(np.full(220,constant,np.float64))
  for tf in ('D','H4','H1'):mk.bars[tf][t]=b
  mk.ref['own'][t]=(b.days,b.c)
 out=S.book_grid48(mk,G.make48('G48C',2,10),{})
 gate=np.asarray(out['events'][TICKERS[0]]['entry_gate'])
 assert gate.dtype.kind=='b' and len(gate)==220
 assert not gate[200:].any(),'C exactly equals own SMA200; strict trend gate must stayfalse'
