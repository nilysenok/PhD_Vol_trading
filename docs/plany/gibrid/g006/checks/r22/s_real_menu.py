"""Same S loading formulas in refining intervals; no historical reader."""
from fractions import Fraction as F
from mpmath import iv
import policies
from exact import rational
from intervals import interval, endpoints, encode, issue


class RealLoadings:
    def __init__(self, names, records):
        self.names = list(names)
        self.rows = {name: tuple((tuple(rational(r['T_' + c]) for c in ['S', 'M', 'F']),
                                  rational(r['Y']) - rational(r['mu_old'])) for r in records[name])
                     for name in names}
        self.cache = {}

    def evaluate(self, context):
        precision = context.dps
        if precision in self.cache:
            return self.cache[precision]
        centers, betas = {c: [] for c in ['S', 'M', 'F']}, {c: [] for c in ['S', 'M', 'F']}
        for name in self.names:
            rows = self.rows[name]
            for j, channel in enumerate(['S', 'M', 'F']):
                if not rows:
                    tm, beta = context.mpf(0), context.mpf(0)
                else:
                    t = [interval(row[0][j]) for row in rows]
                    y = [interval(row[1]) for row in rows]
                    tm = sum(t, context.mpf(0)) / len(t)
                    ym = sum(y, context.mpf(0)) / len(y)
                    # Exact structural constant is proven on rational inputs.
                    if len({row[0][j] for row in rows}) == 1:
                        beta = context.mpf(0)
                    else:
                        denominator = 22 + sum(((v - tm) ** 2 for v in t), context.mpf(0))
                        assert endpoints(denominator)[0] > 0
                        beta = sum(((a - tm) * (b - ym) for a, b in zip(t, y)), context.mpf(0)) / denominator
                centers[channel].append(tm)
                betas[channel].append(beta)
        self.cache[precision] = centers, betas
        return centers, betas

    def snapshot(self):
        iv.dps = 96
        centers, betas = self.evaluate(iv)
        return {name: {c: {'center': encode(centers[c][i]), 'beta': encode(betas[c][i])}
                       for c in ['S', 'M', 'F']} for i, name in enumerate(self.names)}


def issue_real(b, x, mu, errors, market_input, loadings, ready):
    menu, certificates = policies.issue_menu(b, x, mu, errors, None, None, None,
                                            dict(D=ready['D'], U=ready['U'], S=False))
    if not ready['S']:
        return menu, certificates
    a = [1 / rational(u) - 1 / rational(v) for u, v in zip(b, x)]
    def builder(policy):
        def make(context):
            centers, betas = loadings.evaluate(context)
            common = sum(betas['S'], context.mpf(0)) / 17
            magnitudes = [abs(interval(ai) * beta) for i, ai in enumerate(a)
                          for beta in [betas['S'][i], betas['M'][i], betas['F'][i], common]]
            lower = max(endpoints(v)[0] for v in magnitudes)
            upper = max(endpoints(v)[1] for v in magnitudes)
            maximum = interval(lower) + context.mpf([0, 1]) * (interval(upper) - interval(lower))
            scale = 1 + 2 * maximum
            channel = 'S' if policy in ['S', 'SG'] else 'M' if policy == 'SM' else 'F'
            coefficients = [common] * 17 if policy == 'SG' else betas[channel]
            return [context.mpf('.5') + interval(ai) * coefficient *
                    (interval(rational(value)) - center) / (2 * scale)
                    for ai, coefficient, value, center in zip(a, coefficients, market_input[channel], centers[channel])]
        return make
    for policy in ['S', 'SM', 'SF', 'SG']:
        certificate = issue(b, x, mu, builder(policy))
        menu[policy] = certificate['pi']
        certificates[policy] = certificate
        if policy == 'S':
            menu['SN'] = certificate['pi_N']
    return {name: menu[name] for name in policies.MENU}, certificates
