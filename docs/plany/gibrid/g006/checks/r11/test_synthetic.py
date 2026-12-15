"""R11 §19 mandatory synthetic suite; no empirical reader is imported."""
from fractions import Fraction as Q
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from core import Interval,NeedPrecision,EmptyHalf,exact_equal,extreme,deletion,fold_keys,quarter_cut,solve_minimax,half_diagnostic
from numerics import qlike_bounds


def point(a):
    a=np.asarray(a,dtype=object);return a,a.copy()


def brute_minimax(a,b):
    values=[max(x,y) for x,y in zip(a,b)]
    for i,j in combinations(range(len(a)),2):
        si=a[i]-b[i];sj=a[j]-b[j]
        if si!=sj:
            w=-sj/(si-sj)
            if 0<=w<=1:values.append(max(w*a[i]+(1-w)*a[j],w*b[i]+(1-w)*b[j]))
    primal=min(values);lambdas={Q(0),Q(1)}
    for i,j in combinations(range(len(a)),2):
        slope=(a[i]-b[i])-(a[j]-b[j])
        if slope:
            lam=(b[j]-b[i])/slope
            if 0<=lam<=1:lambdas.add(lam)
    dual=max(min(lam*x+(1-lam)*y for x,y in zip(a,b)) for lam in lambdas)
    assert primal==dual
    return primal


def test_duplicates_and_exact_nonidentical_tie():
    y=np.array([1.,1.]);F=np.array([[1.,2.,4.,1.],[2.,1.,4.,2.]])
    assert exact_equal(y,F,[0,1],0,1)=='Q0P1'
    assert exact_equal(y,F,[0,1],0,3)=='identical'
    assert exact_equal(y,F,[0,1],0,2) is None
    lo,hi=qlike_bounds(y[:,None],F);a=lo.sum(0);b=hi.sum(0)
    x=extreme(a,b,equal=lambda j,k:exact_equal(y,F,[0,1],j,k))
    assert x.indices==(0,1,3) and x.Q0P1==(1,) and x.first()==0 and x.gap>0


def test_nearly_equal_requires_real_refinement():
    y=np.array([1.]);F=np.array([[1.,np.nextafter(1.,2.)]])
    lo,hi=qlike_bounds(y[:,None],F)
    eq=lambda j,k:exact_equal(y,F,[0],j,k)
    with pytest.raises(NeedPrecision):extreme(lo.sum(0),hi.sum(0),equal=eq)
    lo,hi=qlike_bounds(y[:,None],F,work=256,q=192)
    assert extreme(lo.sum(0),hi.sum(0),equal=eq).indices==(0,)


def test_deletion_exact_identities_and_tie_limits():
    lo,hi=point([[10,0],[0,2],[2,0]])
    r=deletion(lo,hi,['A','B','C']);f=r['folds'][0]
    assert f['train'].indices==(0,1) and f['j']==0
    assert f['best'].indices==(1,) and f['worst'].indices==(0,)
    assert [v.lo for v in f['parts'][:3]]==[0,10,10]
    Dm,D0,Dp,P,R=r['raw'];C=r['star'].cost
    assert D0-C==P+R and r['dt']==C+P
    assert C.lo<=r['dt'].lo<=Dm.lo<=D0.lo<=Dp.lo
    perm=[2,0,1];s=deletion(lo[perm],hi[perm],np.array(['A','B','C'])[perm])
    assert s['raw']==r['raw'] and s['star'].indices==r['star'].indices


def test_sum_whole_exclusion_before_tie_extrema():
    lo,hi=point([[0,10],[10,0],[1,1]])
    r=deletion(lo,hi,['F','F','T']);f=next(x for x in r['folds'] if x['key']=='F')
    assert f['train'].indices==(0,1) and f['parts'][0].lo==f['parts'][2].hi==10
    assert f['parts'][2].hi!=20 # Not sum of different row-wise maximizers.


def test_empty_training_and_preserved_minimum():
    lo,hi=point([[3,1]])
    r=deletion(lo,hi,['only']);f=r['folds'][0]
    assert f['empty'] and f['nT']==0 and f['train'].indices==(0,1) and f['j']==0
    assert f['parts'][0].lo==1 and f['parts'][1].lo==f['parts'][2].hi==3
    lo,hi=point([[1,4],[1,3],[1,5]])
    r=deletion(lo,hi,['A','B','C']);assert all(f['j']==0 for f in r['folds'])
    assert r['raw'][1]==r['star'].cost and r['raw'][3]==r['raw'][4]==Interval(0,0)


def test_excluded_outcome_does_not_change_train_argmin():
    lo,hi=point([[7,2,9],[1,3,5],[2,3,4]])
    a=deletion(lo,hi,['A','B','C']);lo2=lo.copy();hi2=hi.copy();lo2[0]=hi2[0]=[10000,0,1]
    b=deletion(lo2,hi2,['A','B','C'])
    assert a['folds'][0]['train'].indices==b['folds'][0]['train'].indices==(0,)


def test_same_named_endpoint_subtraction():
    lo=np.array([[1,10],[2,20],[3,30]],object);hi=lo+1
    f=[0,2];full_lo=lo.sum(0);full_hi=hi.sum(0)
    np.testing.assert_array_equal(full_lo-lo[f].sum(0),lo[[1]].sum(0))
    np.testing.assert_array_equal(full_hi-hi[f].sum(0),hi[[1]].sum(0))
    assert not np.array_equal(full_lo-hi[f].sum(0),lo[[1]].sum(0))


def test_group_date_across_quarter_and_year_no_tp_clipping():
    t=pd.to_datetime(['2019-03-31','2019-04-01','2019-12-31']);d=pd.to_datetime(['2019-04-22','2019-04-22','2020-01-22'])
    assert list(fold_keys(t,d,'D'))==['2019-04-22','2019-04-22','2020-01-22']
    assert list(fold_keys(t,d,'M'))==['2019-03','2019-04','2019-12']
    lo,hi=point([[1,2],[2,1]])
    # February is empty: no invented exclusion, no removal of a name/quarter.
    r=deletion(lo,hi,['2019-01','2019-03']);assert [x['key'] for x in r['folds']]==['2019-01','2019-03']


@pytest.mark.parametrize('start,cut',[('2019-01-01','2019-02-15'),('2019-04-01','2019-05-16'),('2019-07-01','2019-08-16'),('2019-10-01','2019-11-16')])
def test_all_calendar_half_boundaries(start,cut):
    assert quarter_cut(start)==pd.Timestamp(cut)
    dates=pd.to_datetime([pd.Timestamp(cut)-pd.Timedelta(days=1),pd.Timestamp(cut)])
    lo,hi=point([[0,2],[2,0]])
    x=half_diagnostic(lo,hi,dates)
    assert x['A']==(0,) and x['B']==(1,) and x['gap']==x['rho']==Interval(1,1) and x['delta']==Interval(2,2)


def test_absent_half_stops_instead_of_dropping_cell():
    lo,hi=point([[1,2],[3,4]])
    with pytest.raises(EmptyHalf):half_diagnostic(lo,hi,pd.to_datetime(['2019-01-01','2019-01-10']))


def test_minimax_opposites_and_equal_slopes():
    x=solve_minimax([Q(0),Q(10)],[Q(10),Q(0)])
    assert x['value']==5 and x['pi']==((0,Q(1,2)),(1,Q(1,2))) and x['delta']==10
    x=solve_minimax([Q(2),Q(3),Q(4)],[Q(0),Q(1),Q(2)])
    assert x['value']==2 and x['lam']==1
    x=solve_minimax([Q(0),Q(0)],[Q(0),Q(0)])
    assert x['value']==x['delta']==0


def test_small_minimax_does_not_imply_cheap_transfer():
    eps=Q(1,100);M=Q(10)
    a=[Q(0),eps,M];b=[M,eps,Q(0)];x=solve_minimax(a,b)
    assert x['value']==x['delta']==eps and b[a.index(min(a))]==M and a[b.index(min(b))]==M


def test_hull_vs_all_pair_brute_force():
    rng=np.random.default_rng(11611)
    for _ in range(50):
        a=[Q(int(x),3) for x in rng.integers(0,30,6)];b=[Q(int(x),5) for x in rng.integers(0,30,6)]
        assert solve_minimax(a,b)['value']==brute_minimax(a,b)


def test_unequal_name_masses_no_renormalization():
    # Two synthetic names, different n_i. Each original name keeps mass1/2.
    lossA=sum([Q(1),Q(1)])/(2*2);lossB=sum([Q(3)]*6)/(2*6)
    assert lossA+lossB==2 and (sum([Q(1),Q(1)])+sum([Q(3)]*6))/8!=2


def test_joint_minimum_exact_intersection():
    lo,hi=point([[0,2,0],[0,0,0]])
    x=half_diagnostic(lo,hi,pd.to_datetime(['2019-01-03','2019-03-03']))
    assert x['joint']==(0,2) and x['rho']==x['delta']==Interval(0,0)


def test_exact_tie_requires_both_q_zero_and_p_one():
    F=np.array([[1.,2.],[2.,1.]])
    assert exact_equal(np.array([1.,2.]),F,[0,1],0,1) is None # P=1, Q!=0.
    F=np.array([[1.,2.],[2.,1.5]])
    assert exact_equal(np.array([1.,3.]),F,[0,1],0,1) is None # Q=0, P!=1.


def test_deletions_against_exhaustive_enumeration():
    rng=np.random.default_rng(11612)
    for _ in range(25):
        a=rng.integers(0,8,(5,4)).astype(object);keys=np.array(['A','A','B','C','C'])
        result=deletion(a,a,keys);h=a.sum(0);jstar=min(range(4),key=lambda j:h[j]);C=h[jstar]
        expected=[0]*5
        for key in ['A','B','C']:
            F=keys==key;train=a[~F].sum(0);held=a[F].sum(0);m=min(train)
            ties=[j for j in range(4) if train[j]==m];j=ties[0]
            parts=[min(held[t] for t in ties),held[j],max(held[t] for t in ties),train[jstar]-m,h[j]-C]
            expected=[x+y for x,y in zip(expected,parts)]
        assert [x.lo for x in result['raw']]==expected and all(x.lo==x.hi for x in result['raw'])


def test_common_and_cellwise_worst_half_are_different():
    a1,b1=[Q(0),Q(1)],[Q(2),Q(0)]
    a2,b2=[Q(0),Q(2)],[Q(1),Q(0)]
    separate=(solve_minimax(a1,b1)['value']+solve_minimax(a2,b2)['value'])/2
    candidates={Q(0),Q(1),Q(1,3),Q(2,3)}
    common=max((min(l*a+(1-l)*b for a,b in zip(a1,b1))+min(l*a+(1-l)*b for a,b in zip(a2,b2)))/2 for l in candidates)
    assert separate==Q(2,3) and common==Q(1,2) and common<separate


def test_data_gate_before_any_read():
    from inputs import read_inputs
    with pytest.raises(AssertionError):read_inputs()


def test_full_cell_on_synthetic_prices_only():
    from compute import cell
    y=np.ones(4);F=np.array([[1.,2.,1.],[2.,1.,2.],[1.,2.,1.],[2.,1.,2.]])
    t=pd.to_datetime(['2019-01-03','2019-01-04','2019-03-03','2019-03-04']);d=t+pd.Timedelta(days=22)
    record,D,M,H=cell(y,F,t,d)
    assert record['bits']==96 and H['joint']==(0,1,2) and H['rho']==Interval(0,0)
    assert len(D['folds'])==4 and len(M['folds'])==2 and D['star'].Q0P1==(1,)


def test_frozen_certificate_validator_on_synthetic_cell():
    import copy
    from compute import cell
    from compare import validate_cell
    y=np.ones(4);F=np.array([[1.,2.,1.],[2.,1.,2.],[1.,2.,1.],[2.,1.,2.]])
    t=pd.to_datetime(['2019-01-03','2019-01-04','2019-03-03','2019-03-04']);d=t+pd.Timedelta(days=22)
    record,_,_,_=cell(y,F,t,d)
    record.update(ticker='A',quarter=1,n=4,n_i=4,names=3,rows=[[str(a.date()),str(b.date())] for a,b in zip(t,d)])
    primary=copy.deepcopy(record);primary['names']=17
    validate_cell(primary,record,y,F,t,d)
    bad=copy.deepcopy(primary);bad['H']['upper']['pi']=[[0,'2']]
    with pytest.raises(AssertionError):validate_cell(bad,record,y,F,t,d)


def test_exact_json_integer_and_fraction_representation():
    from compare import iv,rational
    assert iv([1,2])==iv(['1','2'])==Interval(1,2)
    assert rational('1/3')==Q(1,3)
    for value in [True,1.0]:
        with pytest.raises(ValueError):rational(value)


def test_named_five_interval_contract_mapping():
    from compare import five
    names=['Dminus','D0','Dplus','P','R'];value={key:[str(j),str(j)] for j,key in enumerate(reversed(names))}
    assert five(value)==[value[k] for k in names]
    with pytest.raises(AssertionError):five({'D0':['0','1']})
