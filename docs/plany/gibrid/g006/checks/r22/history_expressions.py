"""Refining real expressions from frozen, already revealed R22 inputs."""
from fractions import Fraction as F
from mpmath import iv
import fit
from exact import rational
from intervals import interval, endpoints, encode, round64, NumericalStop, PRECISIONS


def positive(value, ctx):
    lo, hi = endpoints(value)
    if hi <= 0:
        return ctx.mpf(0)
    return value if lo >= 0 else ctx.mpf([0, 1]) * interval(hi)


class MarketExpression:
    def __init__(self, new, old):
        assert len(new) == len(old) == 22 and min(new + old) > 0
        self.new, self.old = tuple(new), tuple(old)
        self.cache = {}

    def evaluate(self, ctx):
        if ctx.dps not in self.cache:
            mean = sum((interval(v) for v in self.new), ctx.mpf(0)) / 22
            oldmean = sum((interval(v) for v in self.old), ctx.mpf(0)) / 22
            assert endpoints(oldmean)[0] > 0
            tau = sum((interval(v - 1) for v in self.new if v > 1), ctx.mpf(0)) / 22
            fixed = sum((positive(mean * interval(v) / oldmean - 1, ctx) for v in self.old), ctx.mpf(0)) / 22
            g = lambda v: v / (1 + abs(v))
            self.cache[ctx.dps] = {'S': g(tau - fixed), 'M': g(mean), 'F': g(fixed)}
        return self.cache[ctx.dps]


class CoarseModel:
    def __init__(self, records):
        self.n = len(records)
        self.distinct = len({r['target_idx'] for r in records})
        self.cold = self.distinct < 22
        self.rows, self.q, self.cache = [], [], {}
        if not self.cold:
            for record in records:
                if 'feature_tokens' not in record:
                    record['feature_tokens'] = tuple(fit.tokens(record))
                self.rows.append(record['feature_tokens'])
                self.q.append(rational(record['Y']) / rational(record['B']))
            self.constant = [len({row[j] for row in self.rows}) == 1 for j in range(7)]

    @staticmethod
    def features(tokens, ctx):
        out = []
        for value in tokens:
            if isinstance(value, tuple):
                v = ctx.log(interval(value[1]))
                out.append(v / (1 + abs(v)))
            else:
                out.append(interval(value))
        return out

    def parameters(self, ctx):
        if ctx.dps not in self.cache:
            raw = [self.features(row, ctx) for row in self.rows]
            centers = [sum((r[j] for r in raw), ctx.mpf(0)) / self.n for j in range(7)]
            centered = [[ctx.mpf(0) if self.constant[j] else r[j] - centers[j] for j in range(7)] for r in raw]
            q = [interval(v) for v in self.q]
            mean = sum(q, ctx.mpf(0)) / self.n
            if len(set(self.q)) == 1:
                beta = [ctx.mpf(0)] * 7
            else:
                matrix = [[ctx.mpf(22 * int(i == j)) + sum((r[i] * r[j] for r in centered), ctx.mpf(0)) for j in range(7)] for i in range(7)]
                rhs = [sum((r[j] * (y - mean) for r, y in zip(centered, q)), ctx.mpf(0)) for j in range(7)]
                beta = fit.cholesky_solve(matrix, rhs)
            self.cache[ctx.dps] = centers, beta, mean
        return self.cache[ctx.dps]

    def predict(self, query):
        if self.cold:
            return {'mu_saved': float(query['B']), 'cold': True, 'n': self.n, 'dps': 0}
        refinements = []
        for precision in PRECISIONS:
            iv.dps = precision
            try:
                centers, beta, mean = self.parameters(iv)
                phi = self.features(fit.tokens(query), iv)
                value = mean + sum(((v - c) * b for v, c, b in zip(phi, centers, beta)), iv.mpf(0))
                mu = interval(rational(query['B'])) * positive(value, iv)
                saved = round64(mu)
                return {'mu_saved': saved, 'cold': False, 'n': self.n, 'dps': precision,
                        'mu_interval': encode(mu), 'refinements': refinements}
            except NumericalStop as exc:
                refinements.append({'dps': precision, 'reason': str(exc)})
        raise NumericalStop(str(refinements))

    def snapshot(self):
        return {'n': self.n, 'distinct_targets': self.distinct, 'cold': self.cold,
                'precisions': {str(p): {'centers': list(map(encode, c)), 'beta': list(map(encode, b)), 'mean': encode(m)}
                               for p, (c, b, m) in self.cache.items()}}


class Loadings:
    def __init__(self, names, records):
        self.names = list(names)
        self.rows = {name: tuple((r['market_expr'], rational(r['Y']) - rational(r['mu_old'])) for r in records[name]) for name in names}
        self.cache = {}

    def evaluate(self, ctx):
        if ctx.dps not in self.cache:
            centers, betas = {c: [] for c in ['S', 'M', 'F']}, {c: [] for c in ['S', 'M', 'F']}
            for name in self.names:
                rows = self.rows[name]
                materialized = [(expr.evaluate(ctx), interval(y)) for expr, y in rows]
                for channel in ['S', 'M', 'F']:
                    if not rows:
                        tm, beta = ctx.mpf(0), ctx.mpf(0)
                    else:
                        t = [r[0][channel] for r in materialized]
                        y = [r[1] for r in materialized]
                        tm, ym = sum(t, ctx.mpf(0)) / len(t), sum(y, ctx.mpf(0)) / len(y)
                        denominator = 22 + sum(((v - tm) ** 2 for v in t), ctx.mpf(0))
                        assert endpoints(denominator)[0] > 0
                        beta = sum(((a - tm) * (b - ym) for a, b in zip(t, y)), ctx.mpf(0)) / denominator
                    centers[channel].append(tm)
                    betas[channel].append(beta)
            self.cache[ctx.dps] = centers, betas
        return self.cache[ctx.dps]

    def snapshot(self):
        return {str(p): {'centers': {c: list(map(encode, v)) for c, v in centers.items()},
                         'beta': {c: list(map(encode, v)) for c, v in betas.items()}}
                for p, (centers, betas) in self.cache.items()}


    def snapshot_name(self, name):
        i = self.names.index(name)
        return {'n': len(self.rows[name]), 'precisions': {str(p): {
            'center': {c: encode(values[i]) for c, values in centers.items()},
            'beta': {c: encode(values[i]) for c, values in betas.items()}}
            for p, (centers, betas) in self.cache.items()}}
