"""Exact R10_MATH aggregation prototype. No I/O, no empirical inputs."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np


@dataclass(frozen=True)
class Bounds:
    lower: Fraction
    upper: Fraction
    def __post_init__(self):assert self.lower<=self.upper
    def subtract(self,other):return Bounds(self.lower-other.upper,self.upper-other.lower)
    def plus(self,other):return Bounds(self.lower+other.lower,self.upper+other.upper)
    def intersect(self,other):
        lo=max(self.lower,other.lower);hi=min(self.upper,other.upper)
        if lo>hi:raise ValueError('Contradictory certified intervals')
        return Bounds(lo,hi)


def integers(value):
    a=np.asarray(value)
    if np.issubdtype(a.dtype,np.integer):return a.astype(object)
    if a.dtype!=object or not all(type(v) is int for v in a.reshape(-1)):
        raise TypeError('Exact integer endpoints required; no float-to-int truncation')
    return a


def indices(value):
    a=np.asarray(value)
    if not np.issubdtype(a.dtype,np.integer):raise TypeError('Exact integer labels/counts required')
    return a.astype(np.int64,copy=False)


def row_counts(ticker,names):
    t=indices(ticker)
    assert t.ndim==1 and len(t) and t.min()>=0 and t.max()<names
    counts=np.bincount(t,minlength=names)
    assert (counts>0).all(),'Every named security must have a positive immutable count'
    return counts


def reduce_cells(lower,upper,cell,ncells):
    lo=integers(lower);hi=integers(upper);cell=indices(cell)
    assert lo.shape==hi.shape and lo.ndim==2 and len(cell)==len(lo)
    assert np.all(lo<=hi) and len(cell) and 0<=cell.min()<=cell.max()<ncells
    a=np.zeros((ncells,lo.shape[1]),dtype=object);b=a.copy()
    np.add.at(a,cell,lo);np.add.at(b,cell,hi)
    count=np.bincount(cell,minlength=ncells)
    return a,b,count


def parents(lower,upper,mapping,nparents):
    # Accumulate loss sums BEFORE minima, never sums of child minima.
    return reduce_cells(lower,upper,mapping,nparents)[:2]


def partition_risk(lower,upper,cell_ticker,counts,*,q=96,names=17,cell_counts=None):
    counts=indices(counts);cell_ticker=indices(cell_ticker)
    assert len(counts)==names and np.all(counts>0)
    lo=integers(lower);hi=integers(upper)
    assert lo.shape==hi.shape and lo.ndim==2 and len(lo)==len(cell_ticker)
    result=Bounds(Fraction(0),Fraction(0));witness=[];possible=[];certified=[]
    if cell_counts is not None:
        cell_counts=indices(cell_counts)
        assert len(cell_counts)==len(lo) and np.all(cell_counts>=0)
        live=cell_counts>0;assert np.all((cell_ticker[live]>=0)&(cell_ticker[live]<names))
        totals=np.zeros(names,np.int64);np.add.at(totals,cell_ticker[live],cell_counts[live])
        np.testing.assert_array_equal(totals,counts)
    for g,i in enumerate(cell_ticker):
        if cell_counts is not None and cell_counts[g]==0:
            assert np.all(lo[g]==0) and np.all(hi[g]==0)
            witness.append(None);possible.append(tuple());certified.append(None);continue
        assert 0<=i<names
        denom=(1<<q)*names*int(counts[i]);l=int(min(lo[g]));u=int(min(hi[g]))
        result=result.plus(Bounds(Fraction(l,denom),Fraction(u,denom)))
        j=int(np.argmin(hi[g]));witness.append(j)
        possible.append(tuple(k for k in range(lo.shape[1]) if lo[g,k]<=u))
        # Earliest exact minimizer only if every prior competitor is strictly larger.
        proven=all(hi[g,j]<lo[g,k] if k<j else hi[g,j]<=lo[g,k] for k in range(lo.shape[1]) if k!=j)
        certified.append(j if proven else None)
    return result,dict(upper_witness=tuple(witness),possible=tuple(possible),exact_index=tuple(certified))


def bit_bounds(childlo,childhi,n0,n1,ticker,counts,*,q=96,names=17):
    """Each parent occupies two consecutive Z=0,1 child rows."""
    n0=indices(n0);n1=indices(n1);ticker=indices(ticker);counts=indices(counts)
    assert len(counts)==names and (counts>0).all()
    assert len(n0)==len(n1)==len(ticker) and (n0>=0).all() and (n1>=0).all()
    assert ((ticker>=0)&(ticker<names)).all()
    totals=np.zeros(names,np.int64);np.add.at(totals,ticker,n0+n1);np.testing.assert_array_equal(totals,counts)
    lo=integers(childlo);hi=integers(childhi)
    assert lo.shape==hi.shape and lo.shape[0]==2*len(ticker)
    V=Bounds(Fraction(0),Fraction(0));U=V;raw=[]
    for g,i in enumerate(ticker):
        a,b=int(n0[g]),int(n1[g]);assert a>=0 and b>=0
        if a==0:assert np.all(lo[2*g]==0) and np.all(hi[2*g]==0)
        if b==0:assert np.all(lo[2*g+1]==0) and np.all(hi[2*g+1]==0)
        if a==0 or b==0:
            raw.append(dict(parent=g,V=Bounds(Fraction(0),Fraction(0)),U=Bounds(Fraction(0),Fraction(0))));continue
        l0,l1=lo[2*g],lo[2*g+1];h0,h1=hi[2*g],hi[2*g+1]
        den=(1<<q)*names*int(counts[i]);parentlo=int(min(l0+l1));parenthi=int(min(h0+h1))
        vlo=parentlo-int(min(h0))-int(min(h1));vhi=parenthi-int(min(l0))-int(min(l1));assert vhi>=0
        rawV=Bounds(Fraction(vlo,den),Fraction(vhi,den))
        vg=Bounds(max(Fraction(0),rawV.lower),rawV.upper)
        dl=a*l1-b*h0;dh=a*h1-b*l0
        spanlo=max(0,int(max(dl))-int(min(dh)));spanhi=int(max(dh))-int(min(dl));assert spanhi>=0
        ug=Bounds(Fraction(spanlo,den*(a+b)),Fraction(spanhi,den*(a+b)))
        V=V.plus(vg);U=U.plus(ug);raw.append(dict(parent=g,V=rawV,U=ug,D_span_raw=Bounds(Fraction(int(max(dl))-int(min(dh)),den*(a+b)),Fraction(spanhi,den*(a+b)))))
    if V.lower>U.upper:raise ValueError('Contradiction V_lower > U_upper')
    status='certified' if V.upper<=U.lower else 'overlap'
    return V,U,status,raw


def target_status(risk,target=Fraction(31,100)):
    if risk.lower>target:return 'excluded_in_fixed_class'
    if risk.upper<=target:return 'empirical_upper_witness'
    return 'unresolved'


def information_gain(childlo,childhi,n0,n1,ticker,counts,*,q=96,names=17):
    """Direct nonnegative information gain, without computing an extra range metric."""
    lo=integers(childlo);hi=integers(childhi);n0=indices(n0);n1=indices(n1);ticker=indices(ticker);counts=indices(counts)
    assert lo.shape==hi.shape and lo.shape[0]==2*len(ticker)
    result=Bounds(Fraction(0),Fraction(0));raw=[]
    for g,i in enumerate(ticker):
        if n0[g]==0 or n1[g]==0:
            raw.append(Bounds(Fraction(0),Fraction(0)));continue
        den=(1<<q)*names*int(counts[i]);a,b=lo[2*g],lo[2*g+1];c,d=hi[2*g],hi[2*g+1]
        v=Bounds(Fraction(int(min(a+b))-int(min(c))-int(min(d)),den),Fraction(int(min(c+d))-int(min(a))-int(min(b)),den))
        assert v.upper>=0;raw.append(v);result=result.plus(Bounds(max(Fraction(0),v.lower),v.upper))
    return result,raw
