"""Recompute disputed Armijo decisions before any rounding of predictions."""
from decimal import Decimal as D, localcontext


def precise(x,y,u,cash,w,b,a,step,k):
    with localcontext() as ctx:
        ctx.prec = 40
        bound = D(2).ln()
        s = list(map(D,step))
        b = list(map(D,b))
        total = D(k)*sum(d*(p-D(q)+d/2) for d,p,q in zip(s,b,a))
        for row,v,r,c,wt in zip(x,y,u,cash,w):
            vec = list(map(D,row))
            arg = sum(p*q for p,q in zip(vec,b))
            jump = sum(p*q for p,q in zip(vec,s))
            def at(t):
                return D(r)*min(bound,max(-bound,t)).exp()+D(c)
            f,g = at(arg),at(arg+jump)
            total += D(wt)*(D(v)*(1/g-1/f)+(g/f).ln())
        return float(total)
