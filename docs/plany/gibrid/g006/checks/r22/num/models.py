"""Independent portable coarse/loading numbers from artificial records."""
from pathlib import Path
import sys
from fractions import Fraction as F
from mpmath import iv
from portable import I, frac, pack, normalized, Stop

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
import fit


def features(record):
    b, x = frac(record['B']), frac(record['X'])
    errors = list(map(frac, record['errors'][-22:]))
    n = len(errors)
    g = lambda v: v/(1+abs(v))
    if errors:
        mean = sum(errors)/n
        var = sum((v-mean)**2 for v in errors)/n
        moments = [I(g(mean)), I(g(var)), I(g(abs(errors[-1]))), I(F(n,22))]
    else:
        moments = [I(0)]*4
    return [I(1), g(iv.log(I(b))), g(iv.log(I(x/b)))] + moments


def coarse(records):
    n, distinct = len(records), len({r['target_idx'] for r in records})
    empty = dict(n=n, distinct=distinct, cold=True, cold_reason='insufficient_distinct',
                 precision=None, M=None, rhs=None, center=None, beta=None,
                 qbar=None, residual=None)
    if distinct < 22:
        return empty, None
    raw = [features(r) for r in records]
    center = [sum((r[j] for r in raw), I(0))/n for j in range(7)]
    tokens = [fit.tokens(r) for r in records]
    constant = [all(r[j] == tokens[0][j] for r in tokens) for j in range(7)]
    w = [[I(0) if constant[j] else r[j]-center[j] for j in range(7)] for r in raw]
    q = [I(frac(r['Y'])/frac(r['B'])) for r in records]
    qbar = sum(q, I(0))/n
    matrix = [[I(22*int(i==j))+sum((r[i]*r[j] for r in w), I(0)) for j in range(7)] for i in range(7)]
    rhs = [sum((r[j]*(y-qbar) for r,y in zip(w,q)), I(0)) for j in range(7)]
    try:
        beta = fit.cholesky_solve(matrix, rhs)
    except fit.NumericalStop as error:
        raise Stop(str(error)) from error
    cert = [normalized([a*b for a,b in zip(row,beta)],y)['ratio'] for row,y in zip(matrix,rhs)]
    result = dict(n=n, distinct=distinct, cold=False, cold_reason=None,
        precision=iv.dps, M=[[pack(v) for v in row] for row in matrix],
        rhs=list(map(pack,rhs)), center=list(map(pack,center)), beta=list(map(pack,beta)),
        qbar=pack(qbar), residual=cert)
    return result, (center,beta,qbar)


def loading(records, channel):
    n, distinct = len(records), len({r['target_idx'] for r in records})
    if n == 0:
        return dict(n=0,distinct=0,ready=False,cold_reason='empty_training',precision=None,
            center_T=None,center_YminusMu=None,numerator=None,denominator=None,beta=None,
            residual=None,effective_beta=pack(I(0))), (I(0),I(0))
    t = [r['market'][channel](iv) for r in records]
    y = [I(frac(r['Y'])-frac(r['mu_old'])) for r in records]
    tm, ym = sum(t,I(0))/n,sum(y,I(0))/n
    numerator = sum(((a-tm)*(b-ym) for a,b in zip(t,y)),I(0))
    denominator = I(22)+sum(((a-tm)**2 for a in t),I(0))
    beta = numerator/denominator
    residual = normalized([denominator*beta],numerator)['ratio']
    return dict(n=n,distinct=distinct,ready=distinct>=22,
        cold_reason=None if distinct>=22 else 'insufficient_distinct',precision=iv.dps,
        center_T=pack(tm),center_YminusMu=pack(ym),numerator=pack(numerator),
        denominator=pack(denominator),beta=pack(beta),residual=residual,
        effective_beta=pack(beta)), (tm,beta)


def predict(parameters, query):
    if parameters is None:
        return I(frac(query['B']))
    center,beta,qbar = parameters
    value = qbar + sum(((v-c)*b for v,c,b in zip(features(query),center,beta)),I(0))
    from portable import bounds
    lo,hi = bounds(value)
    positive = I(0) if hi<=0 else value if lo>=0 else iv.mpf([0,1])*I(hi)
    return I(frac(query['B']))*positive
