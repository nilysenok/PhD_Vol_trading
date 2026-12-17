"""Synthetic independent arrival/Gaussian references; no primary model imports."""
import itertools
import math

import numpy as np


def future_mean(alpha, phi, q, loading, mean, covariance, distance):
    """Direct diagonal-law formula, including posterior cross covariances."""
    power = np.asarray(phi) ** distance
    future = power[:, None] * covariance * power[None, :]
    future += np.diag(np.asarray(q) * (1 - power ** 2) / (1 - np.asarray(phi) ** 2))
    return np.array([math.exp(float(a) + math.fsum(float(hj)*float(pj)*float(mj)
        for hj, pj, mj in zip(row, power, mean)) + .5 * math.fsum(
        float(row[j])*float(future[j, k])*float(row[k])
        for j in range(len(row)) for k in range(len(row))))
        for a, row in zip(alpha, loading)])


def maximum_mean(alpha, phi, q, loading, mean, covariance):
    """Proved envelope only for diagonal stable A/Q and PSD posterior."""
    if np.any(np.abs(phi) >= 1) or np.any(q < 0):
        raise ValueError('diagonal stationary domain')
    if np.linalg.eigvalsh(covariance).min() < -1e-12:
        raise ValueError('posterior must be PSD')
    stationary = q / (1 - phi ** 2)
    return np.array([math.exp(float(a) + math.fsum(abs(float(x)*float(m))
        for x, m in zip(row, mean)) + .5 * (math.fsum(abs(float(x))*math.sqrt(float(v))
        for x, v in zip(row, np.diag(covariance))) ** 2 + math.fsum(
        float(x)**2 * float(v) for x, v in zip(row, stationary))))
        for a, row in zip(alpha, loading)])


def enumerate_paths(probabilities, horizon):
    """All 2^D Bernoulli paths: hth key strictly within supplied future days."""
    probabilities = tuple(probabilities)
    mass = np.zeros(len(probabilities))
    tail = 0.
    for bits in itertools.product((0, 1), repeat=len(probabilities)):
        probability = math.prod(p if flag else 1-p for p, flag in zip(probabilities, bits))
        arrivals = [d for d, flag in enumerate(bits) if flag]
        if len(arrivals) >= horizon:
            mass[arrivals[horizon-1]] += probability
        else:
            tail += probability
    return mass, tail


def constant_negative_binomial(probability, horizon, days):
    """Independent exact combinatorial hth-success time and binomial tail."""
    mass = np.array([math.comb(d-1, horizon-1) * probability**horizon *
        (1-probability)**(d-horizon) if d >= horizon else 0.
        for d in range(1, days+1)])
    tail = math.fsum(math.comb(days, k)*probability**k*(1-probability)**(days-k)
                     for k in range(min(horizon, days+1)))
    return mass, tail


def weekday_probabilities(origin, weekday, days):
    origin = np.datetime64(origin, 'D')
    dates = origin + np.arange(1, days+1)
    return dates, np.asarray(weekday)[(dates.astype(int)+3) % 7]
