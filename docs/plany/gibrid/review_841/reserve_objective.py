"""Literal original-coordinate dense J/gradient, with Decimal40 accumulation."""
from decimal import Decimal,Context,localcontext,ROUND_HALF_EVEN
import numpy as np

def dec(value):
    return value if isinstance(value,Decimal) else Decimal.from_float(float(value))

def original(x,rho,weights,hpen,beta):
    x=np.asarray(x);hpen=np.asarray(hpen);beta=list(beta)
    n,p=x.shape
    if hpen.shape!=(p,p) or len(beta)!=p or len(rho)!=n or len(weights)!=n:
        raise ValueError('original objective geometry')
    if not np.isfinite(x).all() or not np.isfinite(hpen).all() or not np.array_equal(hpen,hpen.T):
        raise ValueError('finite symmetric original penalty/design')
    with localcontext(Context(prec=40,rounding=ROUND_HALF_EVEN)):
        b=list(map(dec,beta));xx=[[dec(v) for v in row] for row in x]
        hh=[[dec(v) for v in row] for row in hpen]
        if any(v<=0 or not v.is_finite() for v in map(dec,[*rho,*weights])):raise ValueError('positive response/measure')
        eta=[sum(v*c for v,c in zip(row,b)) for row in xx]
        t=[dec(r)*(-e).exp() for r,e in zip(rho,eta)]
        raw=sum(dec(w)*(v+e) for w,v,e in zip(weights,t,eta))
        penalty=sum(b[i]*hh[i][j]*b[j] for i in range(p) for j in range(p))/2
        grad=[sum(dec(w)*xx[s][j]*(1-t[s]) for s,w in enumerate(weights))+sum(hh[j][k]*b[k] for k in range(p)) for j in range(p)]
        return dict(objective=raw+penalty,penalty=penalty,gradient=tuple(grad),gradient_inf=max(map(abs,grad),default=Decimal(0)))

def penalty(active,roughness,calendar_gram,shape):
    private=3*active;n=private+5+15+int(shape)
    h=np.diag([22./17.]*private+[22.]*(n-private))
    h[private+5:private+20,private+5:private+20]=22*(np.eye(15)+np.kron(calendar_gram,roughness))
    return h
