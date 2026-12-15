"""Seventeen registered policies, no historical IO."""
from fractions import Fraction as F
from exact import rational
from intervals import issue, interval
from state import error_signals, g

MENU = ['B', 'X', 'Q0', 'D', 'C', 'DC', 'DN', 'U', 'UP', 'UV', 'UC', 'UN', 'S', 'SM', 'SF', 'SG', 'SN']


def issue_menu(b, x, mu, errors, market_input, centers, betas, ready):
    n = len(b)
    assert n == len(x) == len(mu) == 17
    b, x, mu = [[rational(v) for v in group] for group in [b, x, mu]]
    result = {'B': [0.] * n, 'X': [1.] * n, 'Q0': [.5] * n}
    certificates = {}
    def raw(values):
        return lambda ctx: [interval(v) for v in values]
    def produce(name, builder):
        value = issue(b, x, mu, builder)
        result[name] = value['pi']
        certificates[name] = value
        return value
    if ready['D'] or ready['U']:
        signals = [error_signals(row) for row in errors]
    if ready['D']:
        z = [v['D'] for v in signals]
        d = produce('D', raw(z))
        def coarse(ctx):
            value = []
            for bv, xv, mv in zip(b, x, mu):
                d0 = interval((1 / bv - 1 / xv) * mv) + ctx.log(interval(bv / xv))
                value.append((1 + d0 / (1 + abs(d0))) / 2)
            return value
        produce('C', coarse)
        produce('DC', raw(z[-1:] + z[:-1]))
        result['DN'] = d['pi_N']
    else:
        result.update({name: [.5] * n for name in ['D', 'C', 'DC', 'DN']})
    if ready['U']:
        z = [v['U'] for v in signals]
        u = produce('U', raw(z))
        produce('UP', raw([v['UP'] for v in signals]))
        def variance_only(ctx):
            return [ctx.mpf('.5') + interval(g(row[-1])) /
                    (2 * (1 + ctx.sqrt(interval(signal['variance']))))
                    for row, signal in zip(errors, signals)]
        produce('UV', variance_only)
        produce('UC', raw(z[-1:] + z[:-1]))
        result['UN'] = u['pi_N']
    else:
        result.update({name: [.5] * n for name in ['U', 'UP', 'UV', 'UC', 'UN']})
    if ready['S']:
        a = [1 / bv - 1 / xv for bv, xv in zip(b, x)]
        beta_g = sum((rational(v) for v in betas['S']), F(0)) / 17
        maximum = max(abs(ai * rational(bv)) for i, ai in enumerate(a)
                      for bv in [betas['S'][i], betas['M'][i], betas['F'][i], beta_g])
        scale = 1 + 2 * maximum
        values = {}
        for name, channel in [('S', 'S'), ('SM', 'M'), ('SF', 'F'), ('SG', 'S')]:
            coefficients = [beta_g] * 17 if name == 'SG' else list(map(rational, betas[channel]))
            z = [F(1, 2) + ai * coefficient * (rational(value) - rational(center)) / (2 * scale)
                 for ai, coefficient, value, center in zip(a, coefficients, market_input[channel], centers[channel])]
            values[name] = produce(name, raw(z))
        result['SN'] = values['S']['pi_N']
    else:
        result.update({name: [.5] * n for name in ['S', 'SM', 'SF', 'SG', 'SN']})
    assert set(result) == set(MENU)
    assert all(0 <= p <= 1 for values in result.values() for p in values)
    return {name: result[name] for name in MENU}, certificates
