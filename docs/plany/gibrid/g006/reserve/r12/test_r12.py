"""Card R12. Entirely synthetic, no external sources and no file writes."""
import itertools
from datetime import date,timedelta
from fractions import Fraction as Q
import math
import pytest
import pandas as pd
import exact
import metrics
import decision
import experiment as cli
from selection import MEM, NAMES, POLICIES, B,I,BRK,choose,experts,training,assign,routing,estimate,quarter


def synthetic(n=7,start=date(2014,7,1),y=1.):
    return [(start+timedelta(days=i),i,y) for i in range(n)]


def test_empty_zero_and_edges():
    assert experts([],'AA')=={}
    h=synthetic(65)
    a=experts(h,'AA')
    for j in MEM:
        assert a[h[0][0]][0][j]==1e-4
        assert a[h[j-1][0]][1][j]=='expanding'
        assert a[h[j][0]][1][j]=='window'
        assert a[h[j][0]][0][j]==1.
    z=synthetic(65,y=0.)
    assert all(fb=='prior' for _,flags in experts(z,'AA').values() for fb in flags.values())
    a=exact.components([(0.,{22:1.,5:2.})]*2,5)
    assert a[0].value()==pytest.approx(math.log(2)) and a[1:]==(0,0)


def test_nonequal_set_of_dates_and_quarters():
    q=synthetic(40)
    v=synthetic(30,q[0][0]+timedelta(days=12))
    h={n:training(r,experts(r,n),n,date(2015,1,1)) for n,r in [('A',q),('B',v)]}
    common,est,params,flags,ov=estimate(h,['2014Q2','2014Q3'])
    assert common==['2014Q3'] and ov[0]['jaccard'] is None
    assert 0<ov[1]['jaccard']<1 and flags[-1]['n']==8
    for cnt in [0,1]:
        codes=assign(['A','B'],est,cnt,[])
        assert all(x['A']==x['U']==x['I']==x['C']==22 for x in codes.values())
        assert routing(codes)==(0,0,0,'no_candidates')


def test_split_two_quarters_cyclic_donors():
    z={j:exact.Cost() for j in MEM}
    names=['A','B','C']
    est={}
    for i,t in enumerate(names):
        k={j:Q(int(j!=MEM[i])) for j in MEM}
        est[t]={'all':(z,k),'odd':(z,k),'even':(z,k)}
    codes=assign(names,est,2,[])
    for i,j in itertools.permutations(range(3),2):
        shift=(j-i)%3
        assert codes[names[i]][B[shift-1]]==codes[names[j]]['I']
        assert codes[names[i]][I[shift-1]]==MEM[j]
    assert routing(codes)==(2,2,1,'all_kept')


def test_irAO_window_fallback_and_maturity():
    h=synthetic(135,BRK-timedelta(days=45))
    h[45]=(BRK,45,1e9)
    lev=experts(h,'IRAO')
    for j in MEM:
        assert lev[h[45+j][0]][1][j]=='expanding'
        assert lev[h[45+j][0]][0][j]==1.
        assert lev[h[46+j][0]][1][j]=='window'
    cut=h[85][0]
    pairs=training(h,lev,'IRAO',cut)
    assert all(v<cut and v!=BRK for rows in pairs.values() for _,v,_,_ in rows)
    # 22 observations in January cannot have matured in a 19-day prefix.
    assert not training(h,lev,'IRAO',BRK).get('2015Q1')
    hp=[(t,i,1. if t>=cut else y) for t,i,y in h]
    assert pairs==training(hp,experts(hp,'IRAO'),'IRAO',cut)


def test_held_query_before_current_and_all_future():
    data=synthetic(240)
    t=data[208][0]
    levels=experts(data,'A')
    truncated=experts(data[:208]+[(t,208,0.)],'A')
    changed=[(d,i,10+i if d>=t else val) for d,i,val in data]
    assert levels[t]==truncated[t]==experts(changed,'A')[t]
    assert levels[t][0]=={j:math.fsum(item[2] for item in data[208-j:208])/j for j in MEM}
    cut=date(2015,1,1)
    old=[(d,i,val) for d,i,val in data if d<cut]
    for sequence in [data,changed,old]:
        x={i:sequence for i in NAMES}
        l={i:experts(sequence,i) for i in NAMES}
        result=cli.calc_block(x,l,NAMES,cut,t)[1:]
        if sequence is data:
            reference=result
        assert reference==result


def test_exact_ties_and_tiny_positive_gap():
    u={j:exact.Cost() for j in MEM}
    u[5]=exact.Cost(0,[(Q(4),Q(1,2)),(Q(2),Q(-1))])
    zero={j:Q(0) for j in MEM}
    proof=[]
    assert choose(u,zero,proof,'synthetic')==5 and proof
    zero[5]=Q(1,10**70)
    assert choose(u,zero,proof,'synthetic')==22
    assert exact.resolve(Q(0),[(Q(81),Q(1,4)),(Q(3),Q(-1))])==0
    assert exact.resolve(Q(0),[(Q(18),Q(1)),(Q(2),Q(-1)),(Q(3),Q(-2))])==0


def test_permutations_and_counterexample():
    rows=[(4.,{5:3.,22:v}) for v in [1.,2.,3.,5.]]
    u,k,j=exact.components(rows,5)
    assert k<0 and j==0
    pairs=[(y/d[22],d[22]/d[5]-1,math.log(d[5]/d[22])) for y,d in rows]
    perm=[sum(r*b+g for r,(_,b,g) in zip(order,pairs))/4
          for order in itertools.permutations([a[0] for a in pairs])]
    assert u.value()==pytest.approx(sum(perm)/len(perm))
    assert u.value()+float(k)==pytest.approx(perm[0])


def mock(pick):
    codes={}
    for k,i in enumerate(NAMES):
        d={r:22 for r in POLICIES}
        d.update(E5=5,E63=63,A=5,C=5 if k in pick else 22)
        codes[i]=d
    return codes


def test_counted_addresses_and_controls():
    assert routing(mock([]))[-1]=='none_kept'
    assert routing(mock(range(17)))[-1]=='all_kept'
    assert routing(mock(range(9)))==(17,9,Q(9,17),'split')
    a=[-3,4,0,5]
    for k in range(5):
        losses=[sum(a[j] for j in s) for s in itertools.combinations(range(4),k)]
        assert Q(sum(losses),len(losses))==Q(k,4)*sum(a)


def test_nonlinear_day_and_threshold_feasible():
    codes=mock(range(9))
    rows=[(t,date(2016,2,1),date(2016,3,1),1.,{5:1. if k<9 else 2.,22:2. if k<9 else 1.,63:4.})
          for k,t in enumerate(NAMES)]
    scores=metrics.evaluate(rows,NAMES,codes,Q(9,17),[])
    s,names,dates=scores
    assert s['C/R']['m17']>0 and s['C/A']['m17']>0 and s['C/U']['m17']>0
    assert s['R']['within'] is None and s['R']['day'] is None
    assert s['A']['day']+s['A']['within']==pytest.approx(s['A']['m17'])
    decisions=decision.evaluate('E2016','2016',NAMES,dict(status='split',cold='ready'),scores)
    assert all(x['status']=='pass' for x in decisions if x['mechanism']=='C')
    # Two distinct panel actions with the exact same daily average ratio per mix.
    # A random single swap changes the distribution of that average.
    def loss(a):return a-1-math.log(a)
    assert (loss(.5)+loss(1))/2!=pytest.approx(loss(.75))


def test_realized_rv_zero_and_boundary_do_not_change_requests():
    data={'A':synthetic(30,y=0.)}
    ts=[dict(ticker='A',date=t,E5=1.,E22=1.,E63=1.) for t,_,_ in data['A']]
    a,s=cli.labels(data,ts,date(2014,8,1),False)
    assert len(a)==30 and s==[]
    assert [z['status'] for z in a]==['zero']*8+['outside']*22
    assert metrics.evaluate([],['A'],{},Q(0),[]) is None


def test_delayed_target_cannot_change_codes_and_physical_request_cut():
    cut=date(2015,1,1)
    times=synthetic(220)
    def predict(data):
        levels=experts(data,'A')
        # Request remains known as a calendar key when bars at t are removed.
        price=experts(data+[(cut,len(data),0.)],'A')[cut][0] if data[-1][0]<cut else levels[cut][0]
        mature=training(data,levels,'A',cut)
        return price,mature
    before=[row for row in times if row[0]<cut]
    suffix=[(t,k,(-1.)**k*0.1+10 if t>=cut else v) for t,k,v in times]
    assert predict(before)==predict(times)==predict(suffix)
    assert all(v<cut for rows in predict(before)[1].values() for t,v,y,e in rows)
    # Strict equality at the gate even for a quarter that otherwise continues.
    assert sum(map(len,training(times,experts(times,'A'),'A',times[22][0]).values()))==0


def test_empty_block_rows_and_allowable_tallies():
    g=dict(q_count=0,cold='zero_quarters',N=0,k=0,alpha=0.,status='no_candidates')
    rows=cli.ledger(dict(branch='E2016',block='2016',h=22),g,[],None)
    assert len(rows)==48+17*6
    assert sum(r['attempts'] for r in rows)==39
    steps=decision.evaluate('E2016','2016',NAMES,g,None)
    assert all(row['status']=='unavailable' for row in steps)
