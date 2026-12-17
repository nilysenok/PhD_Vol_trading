"""Synthetic analytic-gradient comparison; independent reference imports no core."""
import numpy as np
from .gradient_reference import fixture, objective, gradient


def packets(logs, known):
    return [(day, [(i, 'POSITIVE', float(np.exp(row[i]))) if mask[i]
                   else (i, 'INVALID', None) for i in range(len(row))])
            for day, (row, mask) in enumerate(zip(logs, known))]


def run():
    from models_v2.gl3v.gibrid.dynamic_joint_a import gradient as primary
    from models_v2.gl3v.gibrid.dynamic_joint_a import gradient_data
    checked = 0; cases = 0; maximum = 0.
    for n, days, seed in ((1, 4, 1921), (3, 4, 7821), (17, 3, 5247)):
        t, c, logs, known = fixture(n, days, seed)
        if n == 3:
            known[1] = False
        data = gradient_data.prepare(packets(logs, known), n)
        result = primary.evaluate(t, c, data, tau=1.37)
        ref_j = objective(t, c, logs, known, 1.37)
        ref_g = gradient(t, c, logs, known, 1.37)
        np.testing.assert_allclose(result['J'], ref_j, atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(result['gradient'], ref_g, atol=2e-9, rtol=2e-9)
        maximum = max(maximum, float(np.max(abs(result['gradient']-ref_g))))
        checked += len(t); cases += 1
        # A constant source-unit shift changes density Jacobian, not gradient.
        units = np.linspace(-1., 1., n)
        shifted_data = gradient_data.prepare(packets(logs+units, known), n)
        shifted = primary.evaluate(t, c+units, shifted_data, tau=1.37)
        np.testing.assert_allclose(shifted['gradient'], ref_g, atol=2e-9, rtol=2e-9)
        np.testing.assert_allclose(shifted['J']-result['J'],
                                   np.broadcast_to(units, logs.shape)[known].sum(),
                                   atol=2e-11, rtol=2e-11)
        # Fixed past packets must ignore an unrelated poisoned future buffer.
        future = np.r_[logs, np.full((2, n), 1e99)]
        same = gradient_data.prepare(packets(future[:days], known), n)
        poisoned = primary.evaluate(t, c, same, tau=1.37)
        np.testing.assert_array_equal(poisoned['gradient'], result['gradient'])
        if n == 3:
            null = t.copy(); null[n:2*n] = 0; null[2*n] = 0
            null_result = primary.evaluate(null, c, data, tau=1.37)
            np.testing.assert_allclose(null_result['gradient'],
                                      gradient(null, c, logs, known, 1.37),
                                      atol=2e-9, rtol=2e-9)
            np.testing.assert_array_equal(null_result['gradient'][n:2*n], np.zeros(n))
            assert null_result['gradient'][2*n] == 0
            empty = gradient_data.prepare(packets(logs, np.zeros_like(known)), n)
            penalty_only = primary.evaluate(t, c, empty, tau=1.37)
            np.testing.assert_allclose(penalty_only['gradient'], t/1.37**2,
                                      atol=2e-11, rtol=2e-11)
    return dict(passed=True, base_cases=cases, original_coordinates_checked=checked,
                largest_primary_reference_gradient_abs=maximum,
                j_atol_rtol=2e-11, gradient_atol_rtol=2e-9,
                actual_source_reads=0, optimizer_runs=0)


if __name__ == '__main__':
    print(run())
