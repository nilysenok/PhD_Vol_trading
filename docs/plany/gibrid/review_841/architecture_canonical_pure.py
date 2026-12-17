"""Independent canonical40-data/mp55 checks, no model/source payloads."""
from decimal import Decimal,localcontext
import numpy as np
import mpmath as mp
from . import architecture_canonical as own
from . import reserve_representation as other


def main():
    m=9;p=48;n=27
    X=np.sin(np.arange(n)[:,None]*.17+np.arange(p)[None,:]*.23)
    Y=np.linspace(.1,2.,n);LJ=np.linspace(.3,1.7,n);D=23;counts=np.arange(n)%5+29
    rho=own.responses(Y,LJ);assert rho==other.responses(Y,LJ)
    assert rho[0]!=Decimal.from_float(float(Y[0]/LJ[0]))
    weights=own.weights(D,counts)
    assert weights[0]!=Decimal.from_float(float(D/(17*counts[0])))
    v=np.arange(15)*.01;M=np.eye(15)+np.einsum('i,j->ij',v,v,optimize=False)
    # Adversarial stored coefficient: float22*M loses information, originalM does not.
    M[0,0]=1e16+2
    problem=own.Original(X,rho,D,counts,M,m)
    beta=[Decimal('.001') for _ in range(p)]
    a=problem.evaluate(beta);b=other.original(X,rho,D,counts,M,beta,m)
    assert tuple(weights)==b['weights']
    with mp.workdps(55):
        for left,right in zip(a['gradient'],b['gradient']):assert abs(left-mp.mpf(str(right)))<=mp.mpf('1e-20')*max(1,abs(left))
        assert abs(a['raw']-mp.mpf(str(b['objective'])))<=mp.mpf('1e-20')*max(1,abs(a['raw']))
        original=22*mp.mpf(float(M[0,0]));rounded=mp.mpf(float(22*M[0,0]))
        assert abs(original-rounded)>1
    # Stable ordinary invented problem for an independent original minimum.
    M[0,0]=1.
    problem=own.Original(X,rho,D,counts,M,m)
    solution=own.solve(problem)
    with localcontext(own.CTX):canonical=[format(+Decimal(s),'E') for s in solution]
    result=own.certify(problem,canonical)
    with mp.workdps(55):assert result['gradient_inf']<=mp.mpf('1e-11')
    wrong=list(canonical);wrong[0]=format(Decimal('.1'),'E')
    try:own.certify(problem,wrong)
    except ValueError:pass
    else:raise AssertionError('original certificate waived')
    print('PASS841 canonicalrho/w40/exactMpenalty/mp55originalminimum+cert; floatrepresentationcounterexamples; actual0')


if __name__=='__main__':main()
