"""Synthetic-only spectral-start oracle; no optimizer or primary imports."""
import numpy as np


def spectral(logs, known, location):
    values = np.where(known, logs-np.asarray(location), 0.)
    names = len(location)
    c0 = np.einsum('di,dj->ij', values, values, optimize=False)/len(values)
    if len(values) < 2:
        return np.zeros(names), 0., np.zeros((names, names)), c0
    c1 = np.einsum('di,dj->ij', values[1:], values[:-1], optimize=False)/(len(values)-1)
    matrix = (c1+c1.T)/2
    matrix -= np.diag(np.diag(matrix))
    loading, rho = eigen_loading(matrix)
    return loading, rho/(1+np.trace(c0)), matrix, c0


def eigen_loading(matrix):
    """Literal exact-eigenvalue tie rule on deliberately exact toy matrices."""
    if not np.any(matrix):
        return np.zeros(len(matrix)), 0.
    eigenvalues, vectors = np.linalg.eigh(matrix)
    magnitude = max(abs(eigenvalues))
    rho = max(eigenvalues[abs(eigenvalues) == magnitude])
    basis = vectors[:, eigenvalues == rho]
    projector = np.einsum('ik,jk->ij', basis, basis, optimize=False)
    for column in projector.T:
        norm = np.sqrt(np.sum(column*column))
        if norm:
            direction = column/norm
            break
    if direction[np.flatnonzero(direction)[0]] < 0:
        direction = -direction
    return np.sqrt(abs(rho))*direction, float(rho)
