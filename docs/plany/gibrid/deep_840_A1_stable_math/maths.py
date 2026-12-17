"""Finite scalar contractions, no BLAS, warning filters or changed tolerances."""
import math
import numpy as np


def dot(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('FINITE_MATCHED_VECTORS_REQUIRED')
    value = math.fsum(float(a)*float(b) for a, b in zip(x, y))
    if not math.isfinite(value):
        raise ArithmeticError('NONFINITE_SCALAR_CONTRACTION')
    return value


def row_dot(x, coefficient):
    x, coefficient = np.asarray(x, float), np.asarray(coefficient, float)
    if x.ndim < 1 or coefficient.ndim != 1 or x.shape[-1] != len(coefficient):
        raise ValueError('SHORT_CONTRACTION_SHAPE')
    result = np.empty(x.shape[:-1])
    for index in np.ndindex(result.shape):
        result[index] = dot(x[index], coefficient)
    return result


def left_vector(v, matrix):
    v, matrix = np.asarray(v), np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != len(v):
        raise ValueError('LEFT_VECTOR_MATRIX_SHAPE')
    return np.array([dot(v, matrix[:, j]) for j in range(matrix.shape[1])])
