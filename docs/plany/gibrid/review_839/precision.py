"""Independent mpmath55 objective/certificate and root-first refinement. Pure arrays only."""
import numpy as np
import mpmath as mp
from scipy.optimize import root
DIGITS=55

def data(x,r,w,pen):
    with mp.workdps(DIGITS):
        cache={}
        def number(v):
            value=float(v)
            if value not in cache:cache[value]=mp.mpf(value)
            return cache[value]
        rows=[[(int(j),number(row[j])) for j in np.flatnonzero(row)] for row in x]
        return dict(x=x,rows=rows,r=[mp.mpf(float(v)) for v in r],w=[mp.mpf(float(v)) for v in w],pen=[mp.mpf(float(v)) for v in pen])

def evaluate(problem,beta):
    with mp.workdps(DIGITS):
        b=[v if isinstance(v,mp.mpf) else mp.mpf(str(v)) for v in beta]
        g=[p*v for p,v in zip(problem['pen'],b)];value=mp.fsum(p*v*v for p,v in zip(problem['pen'],b))/2;wt=[]
        for row,r,w in zip(problem['rows'],problem['r'],problem['w']):
            eta=mp.fsum(v*b[j] for j,v in row);t=r*mp.exp(-eta);value+=w*(t+eta);coef=w*(1-t);wt.append(float(w*t))
            for j,v in row:g[j]+=coef*v
        return value,g,np.array(wt)

def solve_reference(x,r,w,pen):
    def fg(beta):
        shift=np.sum(x*beta,axis=1);t=r*np.exp(-shift)
        g=np.sum(x*(w*(1-t))[:,None],axis=0)+pen*beta
        H=np.einsum('ni,nj,n->ij',x,x,w*t,optimize=False)+np.diag(pen)
        return g,H
    initial=root(lambda b:fg(b)[0],np.zeros(x.shape[1]),jac=lambda b:fg(b)[1],method='hybr',options={'xtol':1.e-11})
    problem=data(x,r,w,pen)
    with mp.workdps(DIGITS):
        beta=[mp.mpf(float(v)) for v in initial.x]
        value,g,wt=evaluate(problem,beta)
        for _ in range(20):
            norm=max(abs(v) for v in g)
            if norm<mp.mpf('1e-22'):break
            H=np.einsum('ni,nj,n->ij',x,x,wt,optimize=False)+np.diag(pen)
            step=np.linalg.solve(H,np.array([float(v) for v in g]))
            for exponent in range(40):
                fraction=mp.mpf(1)/mp.mpf(2)**exponent;candidate=[v-fraction*mp.mpf(float(s)) for v,s in zip(beta,step)]
                other,gg,otherwt=evaluate(problem,candidate)
                if other<value or max(abs(v) for v in gg)<norm:
                    beta=candidate;value,g,wt=other,gg,otherwt;break
            else:raise ArithmeticError('independent high precision refinement stalled')
        assert max(abs(v) for v in g)<mp.mpf('1e-11')
        return beta,problem,float(max(abs(v) for v in g))
