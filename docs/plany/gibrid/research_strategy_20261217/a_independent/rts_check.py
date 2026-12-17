"""Synthetic-only Fisher/RTS parity against the frozen independent MVN oracle."""
import numpy as np
from .gradient_reference import fixture, objective, gradient
from .gradient_primary_check import packets
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient as forward
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient_data, rts_gradient


def compare(t, c, logs, known, selected=None):
    raw = packets(logs, known)
    if selected is not None:
        raw = [raw[d] for d in selected]
    data = gradient_data.prepare(raw, len(c))
    result = rts_gradient.evaluate(t, c, data, 1.37)
    expected = gradient(t, c, logs, known, 1.37)
    np.testing.assert_allclose(result['J'], objective(t, c, logs, known, 1.37),
                               atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(result['gradient'], expected, atol=2e-9, rtol=2e-9)
    old = forward.evaluate(t, c, data, 1.37)
    np.testing.assert_allclose(result['mean'], old['mean'], atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(result['covariance'], old['covariance'], atol=2e-11, rtol=2e-11)
    assert result['state_kind'] == 'FINAL_FILTER_NOT_SMOOTHER'
    assert result['smoother_scope'] == 'PAST_FIT_LIKELIHOOD_ONLY'
    return result, float(np.max(abs(result['gradient']-expected)))


def run():
    maximum = 0.; count = 0
    for n, days, seed in ((1, 4, 1921), (3, 4, 7821), (17, 3, 5247), (17, 6, 3812)):
        t, c, logs, known = fixture(n, days, seed)
        selected = None
        if days == 6:
            known[[1, 3, 4]] = False; selected = [0, 2, 5]
        elif n == 3:
            known[1] = False
        result, error = compare(t, c, logs, known, selected)
        maximum = max(maximum, error); count += len(t)
        units = np.linspace(-1., 1., n)
        shifted, _ = compare(t, c+units, logs+units, known, selected)
        np.testing.assert_allclose(shifted['gradient'], result['gradient'], atol=2e-9, rtol=2e-9)
        if n == 3:
            null = t.copy(); null[n:2*n] = 0.; null[2*n] = 0.
            value, error = compare(null, c, logs, known)
            np.testing.assert_array_equal(value['gradient'][n:2*n], np.zeros(n))
            assert value['gradient'][2*n] == 0
            data = gradient_data.prepare(packets(logs, np.zeros_like(known)), n)
            value = rts_gradient.evaluate(t, c, data, 1.37)
            np.testing.assert_allclose(value['gradient'], t/1.37**2, atol=2e-11, rtol=2e-11)
    # Long prefix: compare distinct O(T*p) forward sensitivities to RTS/Fisher.
    t, c, logs, known = fixture(17, 1000, 9182)
    known[::11] = False
    data = gradient_data.prepare(packets(logs, known), 17)
    slow = forward.evaluate(t, c, data, 1.37)
    fast = rts_gradient.evaluate(t, c, data, 1.37)
    np.testing.assert_allclose(fast['J'], slow['J'], atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(fast['gradient'], slow['gradient'], atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(fast['mean'], slow['mean'], atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(fast['covariance'], slow['covariance'], atol=2e-11, rtol=2e-11)
    # Later fake payload is outside the same prepared past domain.
    future = np.r_[logs, np.full((1, 17), 1e99)]
    poison_data = gradient_data.prepare(packets(future[:1000], known), 17)
    poison = rts_gradient.evaluate(t, c, poison_data, 1.37)
    np.testing.assert_array_equal(poison['gradient'], fast['gradient'])
    return dict(passed=True, direct_mvn_coordinates=count, n17_irregular_gaps=[2, 3],
                direct_mvn_gradient_max_abs=maximum, long_days=1000,
                long_forward_rts_gradient_max_abs=float(np.max(abs(fast['gradient']-slow['gradient']))),
                actual_source_reads=0, optimizer_runs=0)


if __name__ == '__main__':
    print(run())
