"""Standalone complex-step checks against real finite differences, invented data."""
import numpy as np
from .gradient_reference import fixture, objective, gradient


def run():
    t, c, logs, known = fixture(3, 4, 7821)
    g = gradient(t, c, logs, known, 1.37)
    finite = []
    for i in range(len(t)):
        delta = np.zeros_like(t); delta[i] = 2e-5
        finite.append((objective(t+delta, c, logs, known, 1.37)
                       - objective(t-delta, c, logs, known, 1.37))/4e-5)
    np.testing.assert_allclose(g, finite, atol=2e-7, rtol=2e-7)
    np.testing.assert_allclose(g, gradient(t, c, logs, known, 1.37, step=1e-20),
                               atol=2e-11, rtol=2e-11)
    units = np.linspace(-1., 1., 3)
    np.testing.assert_allclose(g, gradient(t, c+units, logs+units, known, 1.37),
                               atol=2e-11, rtol=2e-11)
    poison = logs.copy(); poison[~known] = np.nan
    np.testing.assert_array_equal(g, gradient(t, c, poison, known, 1.37))
    empty = np.zeros_like(known)
    np.testing.assert_allclose(gradient(t, c, logs, empty, 1.37), t/1.37**2,
                               atol=1e-14, rtol=1e-14)
    # Lambda=0 has zero lambda gradient but can have NEGATIVE lambda curvature.
    n = 3; null = np.zeros(4*n+1+n*(n+1)//2)
    null[3*n+1:4*n+1] = -3
    pos = 4*n+1
    for i in range(n):
        for j in range(i+1):
            null[pos] = -1 if i == j else 0
            pos += 1
    equal_logs = np.ones((3, n))*2
    mask = np.ones_like(equal_logs, bool); zero = np.zeros(n)
    null_gradient = gradient(null, zero, equal_logs, mask, 1.37)
    np.testing.assert_array_equal(null_gradient[n:2*n], np.zeros(n))
    assert null_gradient[2*n] == 0
    direction = np.zeros_like(null); direction[n:2*n] = 1e-4
    curvature = (objective(null+direction, zero, equal_logs, mask, 1.37)
                 + objective(null-direction, zero, equal_logs, mask, 1.37)
                 - 2*objective(null, zero, equal_logs, mask, 1.37))/1e-8
    assert curvature < -1
    return dict(passed=True, all_small_coordinates=len(t),
                null_lambda_direction_curvature=float(curvature),
                original_core_files_modified=False, actual_reads=0, optimizer_runs=0)


if __name__ == '__main__':
    print(run())
