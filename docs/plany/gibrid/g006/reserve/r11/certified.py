"""Directed QLIKE, exact tie proofs and two-scenario LP for R11. No file I/O."""
from decimal import Decimal as D, Context, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction as Q
import math


class Refine(ArithmeticError):
    """Raise precision of Decimal *and* the dyadic lattice."""


class Grid:
    def __init__(self, bits):
        self.bits=bits
        self.scale=1<<bits
        precision=bits//2
        self.low=Context(prec=precision,rounding=ROUND_FLOOR)
        self.high=Context(prec=precision,rounding=ROUND_CEILING)
        self.near=Context(prec=precision,rounding=ROUND_HALF_EVEN)
        self.one=D(1)
        self.unit=D(self.scale)

    def loss(self, y, f):
        if not (math.isfinite(y) and math.isfinite(f) and y>0 and f>0):
            raise ValueError('positive finite values only')
        if y==f:
            return 0,0
        y,f=D.from_float(float(y)),D.from_float(float(f))
        down,up=self.low,self.high
        x=down.divide(y,f)
        z=up.divide(y,f)
        # Decimal.ln is correctly rounded to nearest, not directed.
        a=self.near.next_minus(self.near.ln(x))
        b=self.near.next_plus(self.near.ln(z))
        lo=down.subtract(down.subtract(x,self.one),b)
        hi=up.subtract(up.subtract(z,self.one),a)
        lo=max(0,math.floor(down.multiply(lo,self.unit)))
        hi=math.ceil(up.multiply(hi,self.unit))
        assert lo<=hi
        return lo,hi

    def row(self,y,forecasts):
        # Deduplicate arithmetic only. Every inventory index remains an action.
        cache={f:self.loss(y,f) for f in set(forecasts)}
        return tuple(zip(*(cache[f] for f in forecasts)))


def tie(rows,y,f,j,k):
    ratio=Q(1)
    different=[]
    for i in rows:
        a,b=f[i][j],f[i][k]
        if a!=b:
            a,b=Q(float(a)),Q(float(b))
            different.append((Q(float(y[i])),a,b))
            ratio*=a/b
    if not different:
        return 'identical'
    if ratio!=1:
        return None
    if sum(t*(1/a-1/b) for t,a,b in different)==0:
        return 'Q0P1'
    return None


def extreme(sums, rows, y, f, allowed=None, largest=False):
    """Resolve the entire exact argmin or argmax set, returning its first index."""
    lo,hi=sums
    if allowed is None:
        allowed=range(len(lo))
    if largest:
        bound=max(lo[j] for j in allowed)
        candidates=[j for j in allowed if hi[j]>=bound]
    else:
        bound=min(hi[j] for j in allowed)
        candidates=[j for j in allowed if lo[j]<=bound]
    first=candidates[0]
    proofs=[]
    for j in candidates[1:]:
        kind=tie(rows,y,f,first,j)
        if kind is None:
            raise Refine('overlap without exact tie')
        if kind=='Q0P1':
            proofs.append(j)
    # All other ties are identities, including the empty support.
    gaps=([bound-hi[j] for j in allowed if hi[j]<bound] if largest else
          [lo[j]-bound for j in allowed if lo[j]>bound])
    return dict(indices=candidates,Q0P1=proofs,gap=min(gaps,default=None),
                cost=(max(lo[j] for j in candidates),min(hi[j] for j in candidates)))


def envelope(a,b):
    """Exact lower envelope of integer lines b + lambda (a-b)."""
    hull=[]
    for slope,base,j in sorted(((x-y,y,j) for j,(x,y) in enumerate(zip(a,b))),
                               key=lambda q:(-q[0],q[1],q[2])):
        if hull and hull[-1][0]==slope:
            continue
        while hull:
            old,intercept,_,start=hull[-1]
            point=Q(base-intercept,old-slope)
            if start is None or point>start:
                break
            hull.pop()
        hull.append((slope,base,j,point if hull else None))
    # First nonpositive slope determines a maximizing lambda on the real axis.
    pivot=next((k for k,line in enumerate(hull) if line[0]<=0),len(hull))
    if pivot==len(hull):
        lam=Q(1)
    elif pivot==0:
        lam=Q(0)
    else:
        lam=min(Q(1),max(Q(0),hull[pivot][3]))
    p,q=lam.numerator,lam.denominator
    values=[p*x+(q-p)*y for x,y in zip(a,b)]
    low=min(values)
    active=[j for j,v in enumerate(values) if v==low]
    value=Q(low,q)
    one=next((j for j in active if max(a[j],b[j])==value),None)
    if one is not None:
        pi=[(one,Q(1))]
    else:
        j=next(j for j in active if a[j]>b[j])
        k=next(k for k in active if a[k]<b[k])
        sj,sk=a[j]-b[j],a[k]-b[k]
        pi=[(j,Q(-sk,sj-sk)),(k,Q(sj,sj-sk))]
    costs=tuple(sum(w*x[j] for j,w in pi) for x in (a,b))
    assert max(costs)==value and sum(w for _,w in pi)==1
    return dict(lam=lam,value=value,pi=pi,costs=costs)


def stress(a,b,na,nb,bits):
    """Input sums in unweighted dyadic units. Costs conditional on each half."""
    if min(na,nb)<=0:
        raise ValueError('missing half')
    scale=(1<<bits)*na*nb
    def regret(bounds,mult):
        lo,hi=bounds
        left,right=min(lo),min(hi)
        return ([max(0,x-right)*mult for x in lo],[(x-left)*mult for x in hi])
    ra,rb=regret(a,nb),regret(b,na)
    witness=[]
    for x,y in zip(ra,rb):
        cert=envelope(x,y)
        d,j=min((max(u,v),j) for j,(u,v) in enumerate(zip(x,y)))
        cert.update(delta=Q(d,scale),delta_j=j)
        cert['value']/=scale
        cert['costs']=tuple(c/scale for c in cert['costs'])
        assert cert['value']<=cert['delta']<=2*cert['value']
        witness.append(cert)
    return dict(lower=witness[0],upper=witness[1],
                rho=tuple(z['value'] for z in witness),delta=tuple(z['delta'] for z in witness))
