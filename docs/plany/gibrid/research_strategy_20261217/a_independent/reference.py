"""Synthetic-only finite joint Gaussian oracle; no project model imports or IO."""
from dataclasses import dataclass
import numpy as np

def mm(a, b):
    """Explicit contraction avoids this host's spurious NumPy matmul FPE flags."""
    a, b = np.asarray(a), np.asarray(b)
    code = {(1,1): 'i,i->', (2,1): 'ij,j->i',
            (1,2): 'i,ij->j', (2,2): 'ij,jk->ik'}[a.ndim,b.ndim]
    result = np.einsum(code, a, b, optimize=False)
    if not np.isfinite(result).all():
        raise ArithmeticError('nonfinite independent contraction')
    return result


def power(matrix, n):
    result = np.eye(len(matrix))
    for _ in range(n):
        result = mm(result, matrix)
    return result


@dataclass(frozen=True)
class Law:
    alpha: np.ndarray
    transition: np.ndarray
    innovation: np.ndarray
    loading: np.ndarray
    measurement: np.ndarray
    stationary: np.ndarray

def make(alpha, phi, q, loading, measurement):
    (phi, q) = (np.asarray(phi), np.asarray(q))
    if np.any(abs(phi) >= 1) or np.any(q <= 0):
        raise ValueError('stationary domain')
    return Law(np.asarray(alpha), np.diag(phi), np.diag(q), np.asarray(loading), np.asarray(measurement), np.diag(q / (1 - phi * phi)))

def logdensity(residual, covariance):
    if not len(residual):
        return 0.0
    factor = np.linalg.cholesky(covariance)
    white = np.linalg.solve(factor, residual)
    return float((len(residual) * np.log(2 * np.pi) + 2 * np.log(np.diag(factor)).sum() + mm(white, white)) / 2)

def stacked(law, logs, known, horizon=1):
    """Direct full finite MVN, never a Kalman recursion. Days include missing days."""
    (logs, known) = (np.asarray(logs), np.asarray(known, bool))
    (days, names) = logs.shape
    if known.shape != logs.shape or horizon < 0:
        raise ValueError('shape/horizon')
    positions = np.argwhere(known)
    residual = np.array([logs[d, i] - law.alpha[i] + law.measurement[i, i] / 2 for (d, i) in positions])
    powers = [power(law.transition, d) for d in range(days + horizon + 1)]
    covariance = np.empty((len(positions), len(positions)))
    for (j, (d, i)) in enumerate(positions):
        for (k, (e, n)) in enumerate(positions):
            state = mm(powers[d - e], law.stationary) if d >= e else mm(law.stationary, powers[e - d].T)
            covariance[j, k] = mm(mm(law.loading[i], state), law.loading[n])
            if d == e:
                covariance[j, k] += law.measurement[i, n]
    future = days - 1 + horizon
    cross = np.column_stack([mm(mm(powers[future - d], law.stationary), law.loading[i]) for (d, i) in positions]) if len(positions) else np.empty((len(law.transition), 0))
    mean = mm(cross, np.linalg.solve(covariance, residual)) if len(positions) else np.zeros(len(law.transition))
    variance = law.stationary - mm(cross, np.linalg.solve(covariance, cross.T)) if len(positions) else law.stationary.copy()
    nll_log = logdensity(residual, covariance)
    return dict(nll_log=nll_log, nll_rv=nll_log + float(logs[known].sum()), mean=mean, variance=variance, covariance=covariance, point=np.exp(law.alpha + mm(law.loading, mean) + np.einsum('ij,jk,ik->i', law.loading, variance, law.loading) / 2))

def conditional(mean, covariance, matrix, value):
    innovation = mm(mm(matrix, covariance), matrix.T)
    residual = value - mm(matrix, mean)
    gain = np.linalg.solve(innovation, mm(matrix, covariance)).T
    return (mean + mm(gain, residual), covariance - mm(mm(gain, matrix), covariance), logdensity(residual, innovation))

def filter_rows(law, logs, known, split=False):
    """Independent augmented [x, same-day epsilon] recursion for oracle checks."""
    (dim, names) = (len(law.transition), len(law.alpha))
    (mean, covariance) = (np.zeros(dim), law.stationary.copy())
    nll = 0.0
    for (day, (row, mask)) in enumerate(zip(logs, known)):
        if day:
            mean = mm(law.transition, mean)
            covariance = mm(mm(law.transition, covariance), law.transition.T) + law.innovation
        augmented = np.r_[mean, np.zeros(names)]
        full = np.zeros((dim + names, dim + names))
        (full[:dim, :dim], full[dim:, dim:]) = (covariance, law.measurement)
        selected = np.flatnonzero(mask)
        groups = [selected] if not split else [selected[::2], selected[1::2]]
        for group in groups:
            if not len(group):
                continue
            matrix = np.c_[law.loading[group], np.eye(names)[group]]
            value = row[group] - law.alpha[group] + np.diag(law.measurement)[group] / 2
            (augmented, full, value_nll) = conditional(augmented, full, matrix, value)
            nll += value_nll
        (mean, covariance) = (augmented[:dim], full[:dim, :dim])
    return (nll, mean, covariance)

def ahead(law, mean, covariance, days):
    for _ in range(days):
        mean = mm(law.transition, mean)
        covariance = mm(mm(law.transition, covariance), law.transition.T) + law.innovation
    return (mean, covariance, np.exp(law.alpha + mm(law.loading, mean) + np.einsum('ij,jk,ik->i', law.loading, covariance, law.loading) / 2))

def penalized(nll_rv, coordinates, tau):
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be a caller supplied synthetic argument')
    return nll_rv + mm(np.asarray(coordinates), np.asarray(coordinates)) / (2 * tau * tau)
