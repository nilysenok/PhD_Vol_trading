"""Independent R11 mathematics. Pure functions; no paths, data readers or author imports."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction
    def __post_init__(self):
        object.__setattr__(self,'lo',Fraction(self.lo));object.__setattr__(self,'hi',Fraction(self.hi))
        assert self.lo<=self.hi
    def __add__(self,other):return Interval(self.lo+other.lo,self.hi+other.hi)
    def __sub__(self,other):return Interval(self.lo-other.hi,self.hi-other.lo)
    def scale(self,v):
        v=Fraction(v)
        return Interval(self.lo*v,self.hi*v) if v>=0 else Interval(self.hi*v,self.lo*v)
    def intersect(self,other):
        lo=max(self.lo,other.lo);hi=min(self.hi,other.hi)
        if lo>hi:raise ValueError('Incompatible certified intervals')
        return Interval(lo,hi)
    @property
    def width(self):return self.hi-self.lo


ZERO=Interval(0,0)


class NeedPrecision(Exception):pass
class EmptyHalf(Exception):pass


def exact_equal(y,F,rows,j,k):
    """Necessary/sufficient exact tie on a common row set, not epsilon equality."""
    rows=np.asarray(rows,np.int64);a=F[rows,j];b=F[rows,k]
    if np.array_equal(a,b):return 'identical'
    unequal=a!=b;aa=a[unequal];bb=b[unequal];yy=np.asarray(y)[rows][unequal]
    fractions=[(Fraction.from_float(float(v)),Fraction.from_float(float(w))) for v,w in zip(aa,bb)]
    product=Fraction(1)
    for v,w in fractions:product*=v/w
    if product!=1:return None
    Q=sum((Fraction.from_float(float(v))*(1/a-1/b) for v,(a,b) in zip(yy,fractions)),Fraction(0))
    return 'Q0P1' if Q==0 else None


@dataclass(frozen=True)
class Extreme:
    indices: tuple
    Q0P1: tuple
    gap: object
    cost: Interval
    def first(self):return self.indices[0]


def extreme(lo,hi,allowed=None,equal=None,maximum=False):
    lo=np.asarray(lo,dtype=object);hi=np.asarray(hi,dtype=object)
    assert lo.shape==hi.shape and lo.ndim==1 and len(lo) and np.all(lo<=hi)
    allowed=tuple(range(len(lo))) if allowed is None else tuple(sorted(set(allowed)))
    assert allowed and min(allowed)>=0 and max(allowed)<len(lo)
    l,h=(-hi,-lo) if maximum else (lo,hi)
    upper=min(h[j] for j in allowed);pivot=next(j for j in allowed if h[j]==upper)
    candidates=[j for j in allowed if l[j]<=upper];ties=[]
    for j in candidates:
        kind='identical' if j==pivot else (equal(j,pivot) if equal is not None else None)
        point=l[j]==h[j]==l[pivot]==h[pivot]
        if kind is not None or point:ties.append(j)
        else:raise NeedPrecision(f'Overlapping non-ties {pivot},{j}; refine, never call overlap a tie')
    ties=tuple(sorted(ties));assert pivot in ties
    value=Interval(max(l[j] for j in ties),min(h[j] for j in ties))
    other=[j for j in allowed if j not in ties]
    gap=min(l[j]-upper for j in other) if other else None
    if gap is not None:assert gap>0
    nonident=tuple(j for j in ties if j!=ties[0] and equal is not None and equal(j,ties[0])=='Q0P1')
    if maximum:value=Interval(-value.hi,-value.lo)
    return Extreme(ties,nonident,gap,value)


def quarter_cut(date):
    q=pd.Period(pd.Timestamp(date),freq='Q');a=q.start_time;b=(q+1).start_time
    return a+pd.Timedelta(days=(b-a).days//2)


def fold_keys(dates,targets,kind):
    dates=pd.DatetimeIndex(dates);targets=pd.DatetimeIndex(targets)
    assert len(dates)==len(targets) and (targets>dates).all()
    if kind=='D':return targets.strftime('%Y-%m-%d').to_numpy()
    if kind=='M':return dates.strftime('%Y-%m').to_numpy()
    raise ValueError('Only registered D/M experiments')


def sum_pair(lo,hi,rows):
    lo=np.asarray(lo,dtype=object);hi=np.asarray(hi,dtype=object);rows=np.asarray(rows,np.int64)
    if not len(rows):return np.zeros(lo.shape[1],object),np.zeros(lo.shape[1],object)
    return lo[rows].sum(axis=0),hi[rows].sum(axis=0)


def deletion(lo,hi,keys,equality_factory=None):
    """One H cell, unweighted integer units. Each exclusion F is summed first."""
    lo=np.asarray(lo,dtype=object);hi=np.asarray(hi,dtype=object);keys=np.asarray(keys)
    assert lo.shape==hi.shape and lo.ndim==2 and len(lo)==len(keys) and len(lo)>0
    allrows=np.arange(len(lo));hl,hu=sum_pair(lo,hi,allrows)
    equality=lambda rows:None if equality_factory is None else equality_factory(rows)
    star=extreme(hl,hu,equal=equality(allrows));jstar=star.first()
    totals=[ZERO for _ in range(5)];dts=ZERO;folds=[]
    for key in sorted(set(keys)):
        F=np.flatnonzero(keys==key);T=np.flatnonzero(keys!=key);fl,fu=sum_pair(lo,hi,F)
        # Same named integer endpoints cancel precisely because the summands are shared.
        tl=hl-fl;tu=hu-fu
        dl,du=sum_pair(lo,hi,T);np.testing.assert_array_equal(tl,dl);np.testing.assert_array_equal(tu,du)
        train=extreme(tl,tu,equal=equality(T));j=train.first()
        best=extreme(fl,fu,allowed=train.indices,equal=equality(F))
        worst=extreme(fl,fu,allowed=train.indices,equal=equality(F),maximum=True)
        d0=Interval(fl[j],fu[j])
        P=ZERO if jstar in train.indices else Interval(tl[jstar],tu[jstar])-train.cost
        R=ZERO if j in star.indices else Interval(hl[j],hu[j])-star.cost
        dt=Interval(fl[jstar],fu[jstar]) if jstar in train.indices else star.cost-train.cost
        assert P.hi>=0 and R.hi>=0
        P=Interval(max(0,P.lo),P.hi);R=Interval(max(0,R.lo),R.hi)
        d0.intersect(dt+R)
        assert best.cost.lo<=d0.hi and d0.lo<=worst.cost.hi
        values=[best.cost,d0,worst.cost,P,R]
        totals=[a+b for a,b in zip(totals,values)];dts=dts+dt
        folds.append(dict(key=str(key),F=tuple(map(int,F)),nT=len(T),empty=not len(T),train=train,best=best,worst=worst,j=j,parts=tuple(values),dt=dt))
    dminus,d0,dplus,P,R=totals
    (d0-star.cost).intersect(P+R);dts.intersect(star.cost+P)
    assert star.cost.lo<=dts.hi and dts.lo<=dminus.hi and dminus.lo<=d0.hi and d0.lo<=dplus.hi
    return dict(star=star,raw=tuple(totals),folds=tuple(folds),dt=dts)


def _cross(p,q,r):return (q[0]-p[0])*(r[1]-q[1])-(q[1]-p[1])*(r[0]-q[0])


def solve_minimax(a,b):
    """Exact primal convex hull; independent of lower-envelope line search."""
    a=tuple(Fraction(x) for x in a);b=tuple(Fraction(x) for x in b)
    assert len(a)==len(b) and a and min(a)>=0 and min(b)>=0
    points=sorted((x,y,j) for j,(x,y) in enumerate(zip(a,b)))
    pareto=[];lowest=None
    for p in points:
        if lowest is None or p[1]<lowest:pareto.append(p);lowest=p[1]
    hull=[]
    for p in pareto:
        while len(hull)>=2 and _cross(hull[-2],hull[-1],p)<=0:hull.pop()
        hull.append(p)
    candidates=[]
    for x,y,j in hull:candidates.append((max(x,y),((j,Fraction(1)),)))
    for p,q in zip(hull,hull[1:]):
        s=p[0]-p[1];t=q[0]-q[1]
        if s<=0<=t and t>s:
            w=t/(t-s);pi=tuple((j,v) for j,v in [(p[2],w),(q[2],1-w)] if v)
            cost=max(sum(v*a[j] for j,v in pi),sum(v*b[j] for j,v in pi));candidates.append((cost,pi))
    value,pi=min(candidates,key=lambda x:(x[0],x[1]));ca=sum(v*a[j] for j,v in pi);cb=sum(v*b[j] for j,v in pi)
    if len(pi)==2:
        j,k=pi[0][0],pi[1][0];db=b[j]-b[k];lam=db/((a[k]-a[j])+db)
    else:
        j=pi[0][0]
        if a[j]>b[j]:lam=Fraction(1)
        elif b[j]>a[j]:lam=Fraction(0)
        else:
            left,right=Fraction(0),Fraction(1)
            for x,y in zip(a,b):
                slope=(x-a[j])-(y-b[j]);intercept=y-b[j]
                if slope>0:left=max(left,-intercept/slope)
                elif slope<0:right=min(right,-intercept/slope)
                else:assert intercept>=0
            assert left<=right;lam=(left+right)/2
    assert 0<=lam<=1 and all(v>=0 for _,v in pi) and sum(v for _,v in pi)==1
    dual=min(lam*x+(1-lam)*y for x,y in zip(a,b))
    assert dual==max(ca,cb)==value,'Full all-action primal/dual certificate failed'
    delta=min(max(x,y) for x,y in zip(a,b));jdelta=next(j for j,(x,y) in enumerate(zip(a,b)) if max(x,y)==delta)
    return dict(lam=lam,value=value,pi=pi,costs=(ca,cb),delta=delta,delta_j=jdelta)


def half_diagnostic(lo,hi,dates,equality_factory=None):
    lo=np.asarray(lo,dtype=object);hi=np.asarray(hi,dtype=object);dates=pd.DatetimeIndex(dates)
    assert lo.shape==hi.shape and len(dates)==len(lo) and len(lo)>0
    assert len(set(dates.to_period('Q')))==1
    cut=quarter_cut(dates[0]);A=np.flatnonzero(dates<cut);B=np.flatnonzero(dates>=cut)
    if not len(A) or not len(B):raise EmptyHalf('R11H not identifiable; stop rather than drop H')
    eq=lambda rows:None if equality_factory is None else equality_factory(rows)
    al,au=sum_pair(lo,hi,A);bl,bu=sum_pair(lo,hi,B)
    sa=extreme(al,au,equal=eq(A));sb=extreme(bl,bu,equal=eq(B));sl,sh=sum_pair(lo,hi,np.arange(len(lo)));star=extreme(sl,sh,equal=eq(np.arange(len(lo))))
    common=tuple(sorted(set(sa.indices)&set(sb.indices)))
    aa=[];bb=[]
    for j in range(lo.shape[1]):
        ai=ZERO if j in sa.indices else Interval(al[j],au[j])-sa.cost
        bi=ZERO if j in sb.indices else Interval(bl[j],bu[j])-sb.cost
        aa.append(Interval(max(0,ai.lo),ai.hi).scale(Fraction(1,len(A))))
        bb.append(Interval(max(0,bi.lo),bi.hi).scale(Fraction(1,len(B))))
    lower=solve_minimax([x.lo for x in aa],[x.lo for x in bb]);upper=solve_minimax([x.hi for x in aa],[x.hi for x in bb])
    rho=Interval(lower['value'],upper['value']);delta=Interval(lower['delta'],upper['delta'])
    rawgap=(star.cost-sa.cost-sb.cost).scale(Fraction(1,len(lo)))
    gap=ZERO if common else Interval(max(0,rawgap.lo),rawgap.hi)
    assert gap.lo<=rho.hi and rho.lo<=delta.hi and delta.lo<=2*rho.hi
    if common:assert rho.lo==rho.hi==delta.lo==delta.hi==0
    return dict(A=tuple(map(int,A)),B=tuple(map(int,B)),cut=cut,starA=sa,starB=sb,joint=common,raw_gap=rawgap,gap=gap,rho=rho,delta=delta,lower=lower,upper=upper)
