"""Invented 17-name/18-state tests only. No source, fit, files, or model imports."""
from dataclasses import replace
import numpy as np
from . import reference as r

def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)

def fixture():
    rng = np.random.default_rng(74621)
    alpha = rng.normal(0, 0.2, 17)
    phi = np.r_[0.74, rng.uniform(-0.6, 0.8, 17)]
    q = np.r_[1 - phi[0] ** 2, rng.uniform(0.03, 0.15, 17)]
    h = np.c_[rng.normal(0, 0.35, 17), np.eye(17)]
    low = np.tril(rng.normal(0, 0.025, (17, 17))) + np.eye(17) * 0.3
    law = r.make(alpha, phi, q, h, r.mm(low, low.T))
    logs = rng.normal(0, 0.3, (6, 17))
    known = rng.uniform(size=logs.shape) > 0.27
    known[2] = False
    known[4, 5] = False
    return (law, logs, known)

def reduction(law, index):
    """Eliminate a white latent state; preserve observation distribution."""
    assert law.transition[index, index] == 0
    contribution = np.outer(law.loading[:, index], law.loading[:, index]) * law.innovation[index, index]
    keep = np.arange(len(law.transition)) != index
    return r.Law(law.alpha + np.diag(contribution) / 2, law.transition[np.ix_(keep, keep)], law.innovation[np.ix_(keep, keep)], law.loading[:, keep], law.measurement + contribution, law.stationary[np.ix_(keep, keep)])

def run():
    (law, logs, known) = fixture()
    count = 0
    for mask in (known, np.ones_like(known), np.zeros_like(known)):
        direct = r.stacked(law, logs, mask, horizon=0)
        for split in (False, True):
            (nll, mean, variance) = r.filter_rows(law, logs, mask, split)
            close(nll, direct['nll_log'])
            close(mean, direct['mean'])
            close(variance, direct['variance'])
            for h in (1, 5, 22):
                future = r.stacked(law, logs, mask, horizon=h)
                (m, p, point) = r.ahead(law, mean, variance, h)
                close(m, future['mean'])
                close(p, future['variance'])
                close(point, future['point'])
            count += 1
    null_h = law.loading.copy()
    null_h[:, 0] = 0
    null_phi = np.diag(law.transition).copy()
    null_phi[0] = 0
    null_q = np.diag(law.innovation).copy()
    null_q[0] = 1
    null = r.make(law.alpha, null_phi, null_q, null_h, law.measurement)
    reduced_null = reduction(null, 0)
    for h in (1, 5, 22):
        a = r.stacked(null, logs, known, h)
        b = r.stacked(reduced_null, logs, known, h)
        close(a['nll_rv'], b['nll_rv'])
        close(a['point'], b['point'])
    diagonal_noise = replace(reduced_null, measurement=np.diag(np.diag(reduced_null.measurement)))
    assert np.max(abs(r.stacked(reduced_null, logs, known)['mean'] - r.stacked(diagonal_noise, logs, known)['mean'])) > 1e-05
    coordinates = np.r_[np.zeros(18), np.arange(10) / 17]
    close(r.penalized(a['nll_rv'], coordinates, 1.37), r.penalized(b['nll_rv'], coordinates, 1.37))
    count += 1
    for index in (0, 4):
        phi = np.diag(law.transition).copy()
        phi[index] = 0
        white = r.make(law.alpha, phi, np.diag(law.innovation), law.loading, law.measurement)
        quotient = reduction(white, index)
        for h in (1, 5, 22):
            a = r.stacked(white, logs, known, h)
            b = r.stacked(quotient, logs, known, h)
            close(a['nll_log'], b['nll_log'])
            close(a['point'], b['point'])
        count += 1
    mirror_h = law.loading.copy()
    mirror_h[:, 0] *= -1
    mirrored = replace(law, loading=mirror_h)
    base = r.stacked(law, logs, known)
    close(base['nll_rv'], r.stacked(mirrored, logs, known)['nll_rv'])
    close(base['point'], r.stacked(mirrored, logs, known)['point'])
    units = np.linspace(-2.0, 2.0, 17)
    shifted = r.stacked(replace(law, alpha=law.alpha + units), logs + units, known)
    close(shifted['nll_log'], base['nll_log'])
    close(shifted['nll_rv'] - base['nll_rv'], np.broadcast_to(units, logs.shape)[known].sum())
    close(shifted['point'], base['point'] * np.exp(units))
    poison = logs.copy()
    poison[~known] = np.nan
    close(r.stacked(law, poison, known)['point'], base['point'])
    future_payload = np.r_[logs, np.full((2, 17), 1e+99)]
    close(r.stacked(law, future_payload[:len(logs)], known)['point'], base['point'])
    count += 3
    (nll, mean, covariance) = r.filter_rows(law, logs, known)
    (m, p, point) = r.ahead(law, mean, covariance, 5)
    logmean = law.alpha - np.diag(law.measurement) / 2 + r.mm(law.loading, m)
    logvariance = np.einsum('ij,jk,ik->i', law.loading, p, law.loading) + np.diag(law.measurement)
    close(point, np.exp(logmean + logvariance / 2))
    deterministic = np.exp(law.alpha + r.mm(law.loading, m))
    assert np.max(abs(point - deterministic)) > 0.01
    assert not np.allclose(point, point * np.exp(np.diag(law.measurement) / 2))
    propagated_p_only = r.mm(r.mm(r.power(law.transition, 5), covariance), r.power(law.transition, 5).T)
    assert np.max(abs(p - propagated_p_only)) > 0.01
    count += 1
    return dict(passed=True, synthetic_groups=count, names=17, states=18, actual_source_reads=0, model_fits=0, primary_math_imports=0, tau='invented argument 1.37; not a registered hyperparameter')
if __name__ == '__main__':
    print(run())
