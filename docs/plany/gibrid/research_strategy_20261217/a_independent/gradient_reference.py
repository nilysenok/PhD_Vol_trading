"""Independent holomorphic full finite MVN objective, synthetic arguments only."""
import numpy as np


def logdet_pd(matrix):
    """Holomorphic LDL elimination, no conjugation/pivot on a real PD base."""
    work = matrix.copy()
    result = 0.
    for i in range(len(work)):
        pivot = work[i,i]
        if pivot.real <= 0:
            raise ArithmeticError('oracle base is not positive definite')
        result += np.log(pivot)
        column = work[i+1:,i].copy()
        work[i+1:,i+1:] -= np.outer(column,column)/pivot
    return result


def objective(theta, location, logs, known, tau):
    """No Kalman recursion. Complex arguments retain analytic transpose/squares."""
    theta, location, logs = np.asarray(theta), np.asarray(location), np.asarray(logs)
    known = np.asarray(known, bool)
    n = len(location)
    if theta.shape != (4*n+1+n*(n+1)//2,) or tau <= 0:
        raise ValueError('canonical dimension/tau')
    phi = np.tanh(theta[2*n:3*n+1])
    q = np.r_[1-phi[0]**2, np.exp(theta[3*n+1:4*n+1])]
    stationary = q / (1-phi*phi)
    low = np.zeros((n, n), dtype=theta.dtype)
    pos = 4*n+1
    for i in range(n):
        for j in range(i+1):
            low[i, j] = np.exp(theta[pos]) if i == j else theta[pos]
            pos += 1
    noise = np.einsum('ik,jk->ij', low, low, optimize=False)
    loading = np.c_[theta[n:2*n], np.eye(n)]
    alpha = location + theta[:n]
    keys = np.argwhere(known)
    residual = np.array([logs[d, i]-alpha[i]+noise[i, i]/2 for d, i in keys])
    cov = np.empty((len(keys), len(keys)), dtype=theta.dtype)
    for row, (day, i) in enumerate(keys):
        for col, (other, j) in enumerate(keys):
            cov[row, col] = np.sum(loading[i]*loading[j]*stationary*phi**abs(int(day-other)))
            if day == other:
                cov[row, col] += noise[i, j]
    if len(keys):
        # det > 0 on the real PD base; continuous principal log near this base.
        nll = (len(keys)*np.log(2*np.pi)+logdet_pd(cov)
               + np.sum(residual*np.linalg.solve(cov, residual)))/2
    else:
        nll = np.array(0, dtype=theta.dtype)
    return nll+logs[known].sum()+np.sum(theta*theta)/(2*tau*tau)


def gradient(theta, location, logs, known, tau, step=1e-24):
    answer = np.empty(len(theta))
    for index in range(len(theta)):
        perturbed = np.asarray(theta, complex).copy()
        perturbed[index] += 1j*step
        answer[index] = objective(perturbed, location, logs, known, tau).imag/step
    return answer


def fixture(n, days, seed):
    rng = np.random.default_rng(seed)
    theta = np.zeros(4*n+1+n*(n+1)//2)
    theta[:n] = rng.normal(0, .1, n)
    theta[n:2*n] = rng.normal(0, .2, n)
    theta[2*n:3*n+1] = rng.uniform(-.5, .7, n+1)
    theta[3*n+1:4*n+1] = rng.uniform(-2, -.8, n)
    pos = 4*n+1
    for i in range(n):
        for j in range(i+1):
            theta[pos] = -.7 if i == j else rng.normal(0, .02)
            pos += 1
    logs = rng.normal(0, .5, (days, n))
    known = rng.uniform(size=logs.shape) > .3
    return theta, rng.normal(0, .2, n), logs, known
