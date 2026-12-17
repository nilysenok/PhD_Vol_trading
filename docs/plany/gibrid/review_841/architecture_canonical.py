"""841 declared data representation: binary X/M, canonical Decimal40 rho/w."""
from decimal import Decimal,Context,localcontext,ROUND_HALF_EVEN
import numpy as np
import mpmath as mp
from scipy.optimize import root,minimize
from .architecture_solver import moments

CTX=Context(prec=40,rounding=ROUND_HALF_EVEN)


def responses(Y,LJ):
    with localcontext(CTX):
        y,l=list(map(float,Y)),list(map(float,LJ))
        if not all(np.isfinite(v) and v>0 for v in y+l):raise ValueError('POSITIVE_BINARY_LABEL_ANCHOR')
        return tuple(Decimal.from_float(a)/Decimal.from_float(b) for a,b in zip(y,l))


def weights(D,counts):
    if D<=0 or not all(int(n)==n and n>0 for n in counts):raise ValueError('POSITIVE_INTEGER_MEASURE')
    with localcontext(CTX):return tuple(Decimal(int(D))/Decimal(17*int(n)) for n in counts)


class Original:
    def __init__(self,X,rho,D,counts,M,m,shape=True,level=True):
        self.X=np.asarray(X,float);self.rho=tuple(rho);self.w=weights(D,counts)
        self.p=3*m+5+15*int(level)+int(shape)
        assert not shape or level
        assert self.X.shape==(len(rho),self.p) and len(counts)==len(rho) and np.isfinite(self.X).all()
        assert all(isinstance(v,Decimal) and v.is_finite() and v>0 and len(v.as_tuple().digits)<=40 for v in self.rho)
        if level:
            M=np.asarray(M,float);assert M.shape==(15,15) and np.isfinite(M).all() and np.array_equal(M,M.T)
        with mp.workdps(55):
            self.rows=[[(j,mp.mpf(float(x))) for j,x in enumerate(row) if x!=0] for row in self.X]
            self.rr=[mp.mpf(str(v)) for v in self.rho];self.ww=[mp.mpf(str(v)) for v in self.w]
            self.P=[[mp.mpf(0) for _ in range(self.p)] for _ in range(self.p)]
            for j in range(self.p):self.P[j][j]=mp.mpf(22)/17 if j<3*m else mp.mpf(22)
            if level:
                for i in range(15):
                    for j in range(15):self.P[3*m+5+i][3*m+5+j]=22*mp.mpf(float(M[i,j]))
    def evaluate(self,beta):
        with mp.workdps(55):
            b=[mp.mpf(str(v)) for v in beta];assert len(b)==self.p
            g=[mp.fsum(x*v for x,v in zip(row,b)) for row in self.P]
            penalty=mp.fsum(x*v/2 for x,v in zip(b,g));delta=penalty;offset=mp.mpf(0)
            for row,r,w in zip(self.rows,self.rr,self.ww):
                eta=mp.fsum(x*b[j] for j,x in row);delta+=w*(r*mp.expm1(-eta)+eta);offset+=w*r
                error=w*(1-r*mp.exp(-eta))
                for j,x in row:g[j]+=x*error
            return dict(delta=delta,raw=delta+offset,penalty=penalty,gradient=g,
                gradient_inf=max(abs(v) for v in g))
    def float_data(self):
        return self.X,np.array(self.rho,float),np.array(self.w,float),np.array(self.P,float)


def solve(problem):
    X,r,w,P=problem.float_data()
    seed=root(lambda b:moments(X,r,w,P,b)[1],np.zeros(problem.p),
        jac=lambda b:moments(X,r,w,P,b)[2],method='hybr',options={'xtol':1e-11}).x
    if max(abs(moments(X,r,w,P,seed)[1]))>1e-8:
        seed=minimize(lambda b:moments(X,r,w,P,b)[0],seed,
            jac=lambda b:moments(X,r,w,P,b)[1],hess=lambda b:moments(X,r,w,P,b)[2],
            method='trust-exact',options={'gtol':1e-10,'maxiter':200}).x
    with mp.workdps(55):
        beta=[mp.mpf(float(x)) for x in seed]
        for _ in range(24):
            result=problem.evaluate(beta)
            if result['gradient_inf']<mp.mpf('1e-25'):break
            H=moments(X,r,w,P,np.array(beta,float))[2]
            step=np.linalg.solve(H,np.array(result['gradient'],float))
            beta=[b-mp.mpf(float(d)) for b,d in zip(beta,step)]
        assert problem.evaluate(beta)['gradient_inf']<mp.mpf('1e-20')
        return tuple(mp.nstr(v,55) for v in beta)


def certify(problem,strings,precision=40):
    if precision!=40:raise ValueError('CANONICAL_DECIMAL40_REQUIRED')
    beta=[Decimal(str(v)) for v in strings]
    if not all(v.is_finite() and len(v.as_tuple().digits)<=40 and format(v,'E')==str(s) for v,s in zip(beta,strings)):
        raise ValueError('CANONICAL_COEFFICIENT_REQUIRED')
    result=problem.evaluate([str(v) for v in beta])
    with mp.workdps(55):
        if result['gradient_inf']>mp.mpf('1e-11'):raise ValueError('ORIGINAL_CANONICAL_GRADIENT_FAIL')
    return result
