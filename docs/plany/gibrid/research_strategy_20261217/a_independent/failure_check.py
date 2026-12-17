"""Diagnose ONE authorized synthetic stress endpoint, never a new model fit."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .gradient_reference import objective, gradient
from .gradient_primary_check import packets
from ..a_common_stress.exercise import fixture
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient_data
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient as forward
from models_v2.gl3v.gibrid.dynamic_joint_a import rts_gradient


def load():
    root = Path(__file__).parent.parent/'a_common_stress'
    plan = json.loads((root/'PLAN.json').read_text())
    saved = json.loads((root/'output/RESULT.json').read_text())
    values = fixture(plan)
    assert sha256(values.astype('<f8').tobytes()).hexdigest() == saved['fixture_sha256']
    assert saved['result']['status'] == 'DIAGONAL_FAILED'
    assert saved['result']['full'] is None
    diagonal = saved['result']['diagonal']
    return plan, np.array(diagonal['theta']), np.array(saved['result']['location']), np.log(values), saved


def run():
    plan, theta, c, logs, saved = load()
    known = np.ones_like(logs, bool); tau = plan['tau_test_only']
    data = gradient_data.prepare(packets(logs, known), len(c))
    original = forward.evaluate(theta, c, data, tau)
    fisher = rts_gradient.evaluate(theta, c, data, tau)
    diagonal = saved['result']['diagonal']
    np.testing.assert_allclose(original['J'], diagonal['J'], atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(original['gradient'], diagonal['gradient'], atol=2e-9, rtol=2e-9)
    gap = abs(original['gradient']-fisher['gradient'])
    assert max(gap) > 1e5  # This is the preserved failure, never an RTS pass.
    # All222 coordinates against full joint MVN on a short prefix at SAME theta.
    short_logs, short_known = logs[:3], known[:3]
    short = gradient_data.prepare(packets(short_logs, short_known), len(c))
    actual = forward.evaluate(theta, c, short, tau)
    reference = gradient(theta, c, short_logs, short_known, tau)
    np.testing.assert_allclose(actual['J'], objective(theta, c, short_logs, short_known, tau),
                               atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(actual['gradient'], reference, atol=2e-9, rtol=2e-9)
    # Selected central difference on FULL80 original objective, not Fisher score.
    index = int(np.argmax(gap)); delta = np.zeros_like(theta); delta[index] = 2e-6
    finite = (forward.evaluate(theta+delta, c, data, tau)['J']
              - forward.evaluate(theta-delta, c, data, tau)['J'])/4e-6
    np.testing.assert_allclose(finite, original['gradient'][index], atol=1e-4, rtol=2e-5)
    return dict(diagnosis_verified=True, old_rts_passed=False, full_original_J=original['J'],
                largest_bad_coordinate=index, old_rts_gradient_max_abs_error=float(max(gap)),
                short_all_coordinates=len(theta), short_forward_complex_max_abs=float(max(abs(actual['gradient']-reference))),
                selected_full_fd=float(finite), selected_full_original=float(original['gradient'][index]),
                source_reads=0, optimizer_runs=0)


if __name__ == '__main__':
    print(run())
