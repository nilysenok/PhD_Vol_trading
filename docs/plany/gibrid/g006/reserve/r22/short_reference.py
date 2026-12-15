"""Short artificial numerical vectors for old/Fast equality, no source."""
from fractions import Fraction as F
from real import rn64
from model import phi, fit_coarse, coarse_mu
from projection import certify
from posthoc import geometric_control


def reference():
    rows = [{'target': i, 'phi': phi(1.+i/32, 1.5+i/64, [F(i-5, 7)]*22),
             'q': F(1)+F(i, 100)} for i in range(22)]
    fit = fit_coarse(rows)
    B = [float(1+i/3) for i in range(17)]
    X = [float(1.3+i/2+(i % 3)/7) for i in range(17)]
    mu = [float(.9+i*i/13) for i in range(17)]
    score = [F((i*i+3*i) % 17, 17) for i in range(17)]
    out = {'mu': coarse_mu(2., phi(2., 2.5, [F(1, 5)]*22), fit)[0].hex(),
           'beta': [rn64(v)[0].hex() for v in fit['beta']],
           'centers': [rn64(v)[0].hex() for v in fit['center']]}
    for kind, result in [('full', certify(B, X, mu, score)),
                         ('common_mu', certify(B, X, [2.]*17, score)),
                         ('posthoc', geometric_control(B, X, mu, score,
                            [F(1, 34) if i % 2 else 0 for i in range(17)]))]:
        out[kind] = {'rank': result['rank'], 'pi': [p.hex() for p in result['pi']],
                     'pi_N': [p.hex() for p in result['pi_N']]}
    return out
