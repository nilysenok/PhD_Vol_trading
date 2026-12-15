"""Pure R22 model functions. No source path, data reader or stage-S entry."""
from fractions import Fraction
from datetime import date
import math
from _fraction_policy import positive
from real import real, total, mean, g, log, sqrt, maximum, solve, rn64

EPS = Fraction(1, 10**12)


class Prices:
    def __init__(self):
        self.positions, self.S = [], None

    def receive(self, day, value, ticker='SYNTHETIC'):
        if self.positions and day <= self.positions[-1][0]:
            raise ValueError('unsorted or duplicate position')
        valid = value is not None and math.isfinite(value) and value >= 0
        valid = valid and not (ticker == 'IRAO' and day == date(2015, 1, 20))
        q = Fraction.from_float(value) if valid else None
        self.positions.append((day, q))
        if q is not None:
            self.S = q if self.S is None else (21*self.S+2*q)/23

    def issue(self, day):
        if self.positions and self.positions[-1][0] >= day:
            raise ValueError('receipt not strictly before issue')
        valid = [q for _, q in self.positions[-22:] if q is not None]
        b = max(EPS, sum(valid)/len(valid)) if valid else EPS
        x = max(EPS, self.S) if self.S is not None else EPS
        return {'B': float(b), 'X': float(x), 'u': len(self.positions),
                'target_idx': len(self.positions)+23}


def error(B, X, Y):
    return (1/real(B)-1/real(X))*(real(Y)-real(B))


def old_errors(records, cut):
    eligible = [r for r in records if r['received'] <= cut and r['tp'] < cut
                and r['block_cut'] <= r['s'] < r['block_stop']
                and r['block_cut'] <= r['tp'] < r['block_stop'] and r['valid']]
    keys = [(r['branch'], r['block'], r['ticker'], r['target_idx']) for r in eligible]
    if len(set(keys)) != len(keys):
        raise ValueError('archive requires one prechosen representative per target')
    eligible.sort(key=lambda r: (r['received'], r['target_idx'], r['block'], r['s']))
    return [error(r['B'], r['X'], r['Y']) for r in eligible[-22:]]


def phi(B, X, errors):
    e = list(map(real, errors[-22:]))
    m = mean(e)
    variance = mean([(x-m)*(x-m) for x in e])
    last_abs = abs(e[-1]) if e else real(0)
    return [real(1), g(log(real(B))), g(log(real(X)/real(B))),
            g(m), g(variance), g(last_abs), real(Fraction(len(e), 22))]


def fit_coarse(rows):
    if any(len(r['phi']) != 7 for r in rows):
        raise ValueError('seven registered coarse fields required')
    if len({r['target'] for r in rows}) < 22:
        return {'ready': False, 'reason': 'fewer_than_22_distinct_targets'}
    features = [list(map(real, r['phi'][1:])) for r in rows]
    responses = [real(r['q']) for r in rows]
    center = [mean(c) for c in zip(*features)]
    qbar = mean(responses)
    z = [[v-m for v, m in zip(row, center)] for row in features]
    matrix = [[total(row[i]*row[j] for row in z)+22*int(i == j)
               for j in range(6)] for i in range(6)]
    target = [total(row[j]*(q-qbar) for row, q in zip(z, responses)) for j in range(6)]
    return {'ready': True, 'center': center, 'qbar': qbar,
            'beta': solve(matrix, target), 'matrix': matrix, 'rhs': target}


def coarse_mu(B, features, fit):
    if not fit['ready']:
        return float(B), {'method': 'registered cold B'}
    q = fit['qbar']+total((x-m)*b for x, m, b in
                          zip(features[1:], fit['center'], fit['beta']))
    return rn64(real(B)*maximum(0, q))


def personal_scores(errors):
    e = list(map(real, errors[-22:]))
    if len(e) < 22:
        return {'ready': False}
    t = [x-mean(e) for x in e]
    V = mean(x*x for x in t)
    P = total((t[i]+t[i+1])*(t[i]+t[i+1]) for i in range(0, 22, 2))/22
    # V is rational because stored prices, labels and errors are rational.
    U = real(Fraction(10, 21)) if V == real(0) else P/(2*V)
    h = g(e[-1])
    return {'ready': True, 'V': V, 'P': P, 'U_value': U,
            'D': (1+h)/2, 'U': (1+h*(1-U))/2,
            'UP': (1+h*real(Fraction(11, 21)))/2,
            'UV': (1+h/(1+sqrt(V)))/2}


def market_window(rows, cut):
    eligible = [r for r in rows if r['date'] < cut and r['donors'] >= 8]
    if any(not positive(real(r['M'])) for r in eligible):
        raise ValueError('positive exact donor mean required')
    eligible.sort(key=lambda r: r['date'])
    if len({r['date'] for r in eligible}) != len(eligible):
        raise ValueError('duplicate market date')
    if len(eligible) < 44:
        return {'ready': False}
    old = [real(r['M']) for r in eligible[-44:-22]]
    new = [real(r['M']) for r in eligible[-22:]]
    mu, mo = mean(new), mean(old)
    tau = mean(maximum(0, x-1) for x in new)
    price = mean(maximum(0, mu*x/mo-1) for x in old)
    return {'ready': True, 'S': g(tau-price), 'M': g(mu), 'F': g(price)}


def donor_mean(ticker, observations):
    """Observations hold donor RV(d) and its stored B issued strictly before d."""
    if len({name for name, _, _ in observations}) != len(observations):
        raise ValueError('duplicate donor name')
    valid = [(rv, b) for name, rv, b in observations if name != ticker
             and math.isfinite(rv) and rv > 0 and math.isfinite(b) and b > 0]
    if len(valid) < 8:
        return {'ready': False, 'donors': len(valid)}
    return {'ready': True, 'donors': len(valid),
            'M': mean(real(rv)/real(b) for rv, b in valid)}


def slope(rows, name):
    if len({r['target'] for r in rows}) < 22:
        return {'ready': False}
    T = [real(r[name]) for r in rows]
    R = [real(r['Y'])-real(r['mu_old']) for r in rows]
    center, rc = mean(T), mean(R)
    beta = total((x-center)*(y-rc) for x, y in zip(T, R))/(22+total((x-center)*(x-center) for x in T))
    return {'ready': True, 'center': center, 'beta': beta}


def market_scores(B, X, signals, fits):
    if len(B) != 17 or len(signals) != 17 or len(fits) != 17:
        raise ValueError('global 17-name market inputs')
    if not all(s['ready'] and all(f[k]['ready'] for k in ('S', 'M', 'F'))
               for s, f in zip(signals, fits)):
        return {'ready': False}
    a = [1/real(b)-1/real(x) for b, x in zip(B, X)]
    common = mean(f['S']['beta'] for f in fits)
    largest = real(0)
    for ai, f in zip(a, fits):
        for beta in [f[k]['beta'] for k in ('S', 'M', 'F')]+[common]:
            largest = maximum(largest, abs(ai*beta))
    K = 1+2*largest
    out = {'ready': True, 'K': K, 'beta_G': common}
    for rule, channel in [('S', 'S'), ('SM', 'M'), ('SF', 'F'), ('SG', 'S')]:
        out[rule] = [(1+ai*(common if rule == 'SG' else f[channel]['beta'])*
                      (s[channel]-f[channel]['center'])/K)/2
                     for ai, s, f in zip(a, signals, fits)]
    return out


def loss_contrast(B, X, Y):
    return (1/real(B)-1/real(X))*real(Y)+log(real(B)/real(X))


def training_rows(rows, cut):
    return [r for r in rows if r['tp'] < cut and r['received'] <= cut
            and r['block_cut'] <= r['s'] < r['block_stop']
            and r['block_cut'] <= r['tp'] < r['block_stop'] and r['valid']]


def history_stage(*args, **kwargs):
    raise PermissionError('R22 stage S not authorized; M1 is synthetic only')


def evaluate_stage(*args, **kwargs):
    raise PermissionError('R22 stage E not authorized')
