"""R10A. M17 original block weights even in subsets."""
from math import log,fsum,isclose
from decimal import Decimal as D, localcontext
from collections import Counter,defaultdict
from model import BASE,POL,AB

def q(x):
    return x-1-log(x)

def weighted(obs):
    keep=[r for r in obs if r["Y"] is not None and r["Y"]>0]
    count=Counter(r["ticker"] for r in keep)
    return [(1/(17*count[r["ticker"]]),r) for r in keep]

def aggregate(weighted_rows):
    dated=defaultdict(list)
    for w,r in weighted_rows:dated[r["tp"]].append((w,r))
    out={}
    for rule in BASE+POL:
        total=[];between=[];within=[]
        for items in dated.values():
            mass=fsum(w for w,r in items)
            z=[(w,r["Y"]/r[rule]) for w,r in items]
            mid=z[0][1] if len(z)==1 else fsum(w*x for w,x in z)/mass
            between.append(mass*q(mid))
            total.extend(w*q(x) for w,x in z)
            within.extend(w*q(x/mid) for w,x in z)
        v,d,u=map(fsum,(total,between,within))
        assert isclose(v,d+u,abs_tol=1e-14,rel_tol=1e-13)
        out[rule]=(v,d,u)
    return out

def saving(rows,out,rule,ref):
    changed=[(w,r) for w,r in rows if r[rule]!=r[ref]]
    if not changed:return (0.,0.,0.)
    v,d,u=(a-b for a,b in zip(out[ref],out[rule]))
    if abs(v)<1e-12 or abs(u)<1e-12:
        with localcontext() as ctx:
            ctx.prec=80
            # Reconstruct integer denominators (17*n_i) instead of rounded weights.
            day=defaultdict(list)
            for w,r in rows:day[r["tp"]].append((D(1)/round(1/w),r))
            def evaluate(which):
                total=part=D(0)
                for grp in day.values():
                    ratios=[(w,D(r["Y"])/D(r[which])) for w,r in grp]
                    mass=sum(w for w,x in ratios)
                    mid=ratios[0][1] if len(ratios)==1 else sum(w*x for w,x in ratios)/mass
                    total+=sum(w*(x-1-x.ln()) for w,x in ratios)
                    part+=mass*(mid-1-mid.ln())
                return total,part,total-part
            return tuple(float(x-y) for x,y in zip(evaluate(ref),evaluate(rule)))
    return v,d,u
