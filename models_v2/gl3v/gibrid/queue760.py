"""K763. Past-only Newton steps on relative execution risks."""
from decimal import Decimal as D
from fractions import Fraction
import numpy as np
from . import queue746 as prev,queue757 as z,queue758 as w,queue759 as u

KEYS='NSV'
ZERO=D(0)


def features(grid):
    def row(a):
        n,s,v,e,h=[Fraction(t,u.UNIT+t) for t in a]
        mean=(n+s+v)/3
        return h,e,mean,n-mean,s-mean,v-mean
    shape=grid.shape[:2]
    values=grid[...,4:].reshape(-1,5)
    assert np.min(values)>=0
    return np.array([row(a) for a in values.tolist()],dtype=float).reshape(*shape,6)


def support(archive,cut):
    good=[(s[ok],v[ok],i[ok]) for s,v,i,y,xp,x,ok in archive]
    prev.support(archive,cut)
    meta=prev.support(good,cut)
    ready=meta['days']>=22 and meta['names']==17
    if archive:
        s,v,i,y,xp,x,ok=map(np.concatenate,zip(*archive))
    for j,key in enumerate(KEYS):
        days=names=0
        if archive:
            use=ok&(x[:,j+3]!=0)
            days=len(np.unique(s[use]))
            names=len(np.unique(i[use]))
        meta['days'+key]=days
        meta['names'+key]=names
        ready=ready and days>=22 and names>=9
    return meta,ready


def parents(x,theta):
    h,e,m=theta
    a=[(h*u+e*v)/2 for u,v in zip(*x[:2])]
    return a,[a0+m*v for a0,v in zip(a,x[2])]


def fit(archive,cut):
    if not support(archive,cut)[1]:
        return [ZERO]*3,[(ZERO,[ZERO]*17) for _ in KEYS]
    s,v,i,y,xp,x,ok=map(np.concatenate,zip(*archive))
    _,inv,ns=np.unique(s,return_counts=True,return_inverse=True)
    data=([a/b for a,b in zip(z.decimal(y),z.decimal(xp))],ns[inv].tolist(),i.tolist())
    cols=[z.decimal(v) for v in x.T]
    cold=[ZERO]*len(i)
    theta=[w.slopes(c,cold,*data)[0] for c in cols[:2]]+[ZERO]
    a,_=parents(cols,theta)
    theta[2]=w.slopes(cols[2],a,*data)[0]
    _,l=parents(cols,theta)
    return theta,[w.slopes(c,l,*data) for c in cols[3:]]


def actions(x,model):
    theta,slopes=model
    cols=[z.decimal(v.ravel()) for v in np.moveaxis(x,-1,0)]
    a,l=parents(cols,theta)
    adj={'A':a,'L':l}
    for key,c,(g,t) in zip(KEYS,cols[3:],slopes):
        for suffix,weights in [('G0',[g]*17),('I0',t),('S0',t[-1:]+t[:-1])]:
            adj[key+suffix]=[p+weights[j%17]*d for j,(p,d) in enumerate(zip(l,c))]
    ans={k:np.asarray(v,dtype=float).reshape(-1,17) for k,v in adj.items()}
    assert max(np.max(abs(a)) for a in ans.values())<=.375
    return ans


def by_sign(y,xp,b,l,sign):
    valid=y>0
    sizes=(17*valid.sum(0)[np.where(valid)[1]]).tolist()
    cols=[z.decimal(v[valid]) for v in (y,xp,b,l)]
    values=[ZERO]*3
    for (level,base,t,a),n,sgn in zip(zip(*cols),sizes,sign[valid].tolist()):
        if t!=a:
            values[sgn]+=(level/base*(a-t)+((1+t)/(1+a)).ln())/n
    return tuple(map(float,[values[1],values[-1],values[0]]))


def effects(y,v,xp,adjust,sign):
    for row in w.effects(y,v,xp,adjust):
        rule=row['rule']
        parts=by_sign(y,xp,adjust[rule],adjust['L'],sign) if rule.endswith('I0') else (0.,)*3
        row.update(zip(('same','opposite','zero'),parts))
        yield row
