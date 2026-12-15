"""Ideal-delta source for R22_M1_POST, recomputed at the requested precision."""
import mpmath as mp
from real import real, evaluate
from projection import matrix, projector, matvec, certify


def ideal_source(B, X, mu, z):
    rows = matrix(B, X, mu)
    active = [i for i in range(17) if real(B[i]) != real(X[i])]
    same_mu = len(set(real(mu[i]) for i in active)) <= 1
    def at_precision(precision):
        mp.iv.dps = precision
        out = [mp.iv.mpf(0) for _ in range(17)]
        if not active:
            return out
        sub = [rows[i] for i in active]
        cache = {}
        q, rank, _ = projector(sub, [mp.iv.mpf(1)]*len(active), same_mu, cache)
        if rank == len(active) or len(set(real(z[i]) for i in active)) == 1:
            return out
        v = [evaluate(z[i], cache) for i in active]
        delta = [x/(2*mp.iv.sqrt(17)) for x in matvec(q, v)]
        for i, d in zip(active, delta):
            out[i] = d
        return out
    return at_precision


def geometric_control(B, X, mu, z, weights):
    return certify(B, X, mu, z, weights=weights,
                   input_delta=ideal_source(B, X, mu, z))
