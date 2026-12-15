"""Synthetic inputs only. No project data source, reader, or author module."""
from fractions import Fraction
import numpy as np
import pytest
from intervals import qlike_bounds,decode_binary64,constants,verify_claim
from aggregate import Bounds,reduce_cells,parents,partition_risk,bit_bounds,row_counts,target_status


def reference_log(x,terms=80):
    # Independent exact-rational direct summation, not fixed-point Horner.
    k=x.numerator.bit_length()-x.denominator.bit_length()
    u=x/Fraction(2)**k
    if u<1:u*=2;k-=1
    assert 1<=u<2
    def series(v):
        a=(v-1)/(v+1)
        partial=2*sum((a**(2*j+1)/(2*j+1) for j in range(terms)),Fraction(0))
        tail=2*a**(2*terms+1)/((2*terms+1)*(1-a*a))
        return partial,partial+tail
    lo,hi=series(u);l2,h2=series(Fraction(2))
    return (lo+k*l2,hi+k*h2) if k>=0 else (lo+k*h2,hi+k*l2)


def test_exact_decoding():
    v=np.array([np.nextafter(0.,1.),np.finfo(float).tiny,np.nextafter(np.finfo(float).tiny,0.),1.,1.5,np.finfo(float).max])
    m,e=decode_binary64(v)
    for value,a,b in zip(v,m,e):assert Fraction(int(a))*Fraction(2)**int(b)==Fraction.from_float(float(value))


@pytest.mark.parametrize('y,f',[(1.,1.),(1.,np.nextafter(1.,2.)),(np.nextafter(1.,0.),1.),(2.,1.),(1.,2.),(.25,7.3),(np.nextafter(0.,1.),1.),(1.,np.nextafter(0.,1.)),(np.finfo(float).max,np.nextafter(0.,1.)),(np.nextafter(0.,1.),np.finfo(float).max)])
def test_certified_against_rational(y,f):
    lo,hi=qlike_bounds(np.array([y]),np.array([f]));r=Fraction.from_float(y)/Fraction.from_float(f)
    ll,lh=reference_log(r);a=max(Fraction(0),r-1-lh);b=max(Fraction(0),r-1-ll)
    assert Fraction(int(lo[0]),1<<96)<=a<=b<=Fraction(int(hi[0]),1<<96)
    if y==f:assert lo[0]==hi[0]==0


def test_random_and_escalation():
    rng=np.random.default_rng(4113);y=np.exp(rng.uniform(-20,20,12));f=np.exp(rng.uniform(-20,20,12))
    lo,hi=qlike_bounds(y,f);l2,h2=qlike_bounds(y,f,work=192,q=160)
    for v,z,a,b,c,d in zip(y,f,lo,hi,l2,h2):
        r=Fraction.from_float(float(v))/Fraction.from_float(float(z));ll,lh=reference_log(r)
        assert Fraction(int(a),1<<96)<=r-1-lh<=r-1-ll<=Fraction(int(b),1<<96)
        assert Fraction(int(a),1<<96)<=Fraction(int(c),1<<160)<=Fraction(int(d),1<<160)<=Fraction(int(b),1<<96)


def test_invalid_inputs_and_broadcast():
    with pytest.raises(TypeError):qlike_bounds(np.array([1],int),np.array([1.]))
    for a in [0.,-1.,np.nan,np.inf]:
        with pytest.raises(ValueError):qlike_bounds(np.array([a]),np.array([1.]))
    lo,hi=qlike_bounds(np.array([1.,2.])[:,None],np.array([[1.,2.,3.],[1.,2.,3.]]))
    assert lo.shape==hi.shape==(2,3) and lo[0,0]==hi[0,0]==0 and lo[1,1]==hi[1,1]==0


def test_no_overlap_certification():
    l=np.array([3,3,3],object);u=np.array([5,5,5],object)
    c,b,z=verify_claim(l,u,np.array([2,4,0],object),np.array([6,7,2],object))
    np.testing.assert_array_equal(c,[True,False,False]);np.testing.assert_array_equal(b,[False,False,True]);np.testing.assert_array_equal(z,[False,True,False])


def test_integer_reduction_and_unequal_counts():
    cell=np.array([0,1,1,2,2,3,3,3]);ticker=np.array([0]*3+[1]*5);counts=row_counts(ticker,2)
    losses=np.array([[0,4],[4,0],[4,0],[1,3],[1,3],[1,3],[1,3],[1,3]],object)
    lo,hi,n=reduce_cells(losses,losses,cell,4)
    np.testing.assert_array_equal(lo,[[0,4],[8,0],[2,6],[3,9]]);np.testing.assert_array_equal(n,[1,2,2,3])
    pl,pu=parents(lo,hi,np.array([0,0,1,1]),2)
    risk,_=partition_risk(lo,hi,[0,0,1,1],counts,q=0,names=2)
    parent,_=partition_risk(pl,pu,[0,1],counts,q=0,names=2)
    assert risk==Bounds(Fraction(1,2),Fraction(1,2)) and parent.lower==Fraction(7,6)
    V,U,status,raw=bit_bounds(lo,hi,n[::2],n[1::2],[0,1],counts,q=0,names=2)
    assert V.lower==V.upper==Fraction(2,3) and U.lower==U.upper==Fraction(8,9) and status=='certified'
    assert parent.subtract(risk)==V


def test_tight_bound_empty_bit_and_minimizers():
    a=np.array([[0,3],[3,0]],object);count=np.array([3])
    V,U,status,_=bit_bounds(a,a,[1],[2],[0],count,q=0,names=1)
    assert V==U==Bounds(Fraction(1),Fraction(1)) and status=='certified'
    a=np.array([[0,0],[2,3]],object)
    V,U,status,_=bit_bounds(a,a,[0],[3],[0],count,q=0,names=1);assert V==U==Bounds(Fraction(0),Fraction(0))
    risk,w=partition_risk(np.array([[0,1],[0,0]],object),np.array([[2,3],[0,0]],object),[0,0],count,q=0,names=1)
    assert w['possible'][0]==(0,1) and w['exact_index'][0] is None
    assert w['exact_index'][1]==0 # Exact tie, earliest j only.


def test_target_exact_rational_and_contradictions():
    assert target_status(Bounds(Fraction(31,100),Fraction(31,100)))=='empirical_upper_witness'
    assert target_status(Bounds(Fraction(3101,10000),Fraction(32,100)))=='excluded_in_fixed_class'
    assert target_status(Bounds(Fraction(30,100),Fraction(32,100)))=='unresolved'
    with pytest.raises(ValueError):Bounds(Fraction(0),Fraction(1)).intersect(Bounds(Fraction(2),Fraction(3)))


def test_finer_claim_grid_not_overlap():
    from intervals import certify_claim
    y=np.array([1.,1.,2.,1.]);f=np.array([1.,np.nextafter(1.,2.),1.,2.])
    lo,hi=qlike_bounds(y,f)
    result=certify_claim(y,f,lo,hi)
    assert result['proven'].all() and not result['contradictory'].any() and not result['unresolved'].any()
    badlo=lo.copy();badhi=hi.copy();badlo[1]=badhi[1]=0
    result=certify_claim(y,f,badlo,badhi)
    assert result['contradictory'][1] and result['proven'][[0,2,3]].all()
    # The finer internal interval can refute a point on the edge of a coarse interval.
    badlo[1]=badhi[1]=1;result=certify_claim(y,f,badlo,badhi)
    assert result['contradictory'][1]
    with pytest.raises(TypeError):certify_claim(y,f,np.zeros(4,dtype=object)+.5,badhi)


def test_empty_context_and_integer_type_guards():
    with pytest.raises(TypeError):reduce_cells(np.array([[.1]]),np.array([[.2]]),[0],1)
    with pytest.raises(TypeError):partition_risk(np.array([[.1]],object),np.array([[.2]],object),[0],[1],q=0,names=1)
    empty=np.array([[0,0],[1,2]],object)
    risk,w=partition_risk(empty,empty,[0,0],[1],q=0,names=1,cell_counts=[0,1])
    assert w['upper_witness'][0] is None and w['exact_index'][0] is None and w['possible'][0]==tuple()
    with pytest.raises(AssertionError):bit_bounds(np.array([[1,0],[2,3]],object),np.array([[1,0],[2,3]],object),[0],[3],[0],[3],q=0,names=1)


def test_geometry_no_silent_cast_or_missing_mass():
    with pytest.raises(TypeError):row_counts([0.,1.],2)
    a=np.array([[0,1]],object)
    with pytest.raises(TypeError):reduce_cells(a,a,[.5],1)
    with pytest.raises(TypeError):partition_risk(a,a,[0.],[1],q=0,names=1)
    with pytest.raises(AssertionError):partition_risk(a,a,[0],[2],q=0,names=1,cell_counts=[1])
    with pytest.raises(AssertionError):bit_bounds(np.array([[0],[1]],object),np.array([[0],[1]],object),[1],[1],[0],[3],q=0,names=1)


def test_refine_unresolved_never_call_it_pass():
    from intervals import certify_claim
    y=np.array([2.]);f=np.array([1.]);lo,hi=qlike_bounds(y,f,work=192,q=112)
    # Wrong singleton at a coarse boundary: overlap is unresolved at first precision.
    a=certify_claim(y,f,lo,lo,q=112,work_sequence=(128,))
    assert a['unresolved'][0] and not a['proven'][0] and not a['contradictory'][0]
    b=certify_claim(y,f,lo,lo,q=112,work_sequence=(128,192))
    assert b['stages'][0]['unresolved']==1 and b['contradictory'][0] and not b['unresolved'][0]


def test_third_action_can_defeat_both_branch_winners():
    a=np.array([[0,10,2],[10,0,2]],object)
    V,U,status,_=bit_bounds(a,a,[1],[1],[0],[2],q=0,names=1)
    assert V.lower==V.upper==2 and U.lower==U.upper==5 and status=='certified'
    p,_=parents(a,a,[0,0],1)
    risk,w=partition_risk(p,p,[0],[2],q=0,names=1,cell_counts=[2])
    assert w['exact_index']==(2,) and risk.lower==2
