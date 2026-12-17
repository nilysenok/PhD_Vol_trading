"""Read-only closure of the authorized SAME synthetic stress technical retry."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .failure_check import load
from .gradient_primary_check import packets
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient_data, gradient


def run():
    here = Path(__file__).parent
    root = here.parent/'a_common_stress'
    proof = json.loads((here/'ADJOINT_RESULT.json').read_text())
    for path, digest in proof['files'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    plan, _, _, logs, original = load()
    path = root/'output_adjoint1/RESULT.json'
    assert sha256(path.read_bytes()).hexdigest() == '86cbe5423f8f93be2e02bff2decdf88441df243daaa98965e6cc018bf083979b'
    payload = json.loads(path.read_text()); result = payload['result']
    intent = json.loads((root/'output_adjoint1/RUN_INTENT.json').read_text())
    old_intent = json.loads((root/'output/RUN_INTENT.json').read_text())
    assert intent['plan_sha256'] == old_intent['plan_sha256'] == sha256((root/'PLAN.json').read_bytes()).hexdigest()
    assert intent['independent_result_sha256'] == sha256((here/'ADJOINT_RESULT.json').read_bytes()).hexdigest()
    old_sha = sha256((root/'output/RESULT.json').read_bytes()).hexdigest()
    assert intent['original_failed_result_sha256'] == payload['original_failed_result_sha256'] == old_sha
    assert payload['fixture_sha256'] == original['fixture_sha256']
    assert payload['source_reads'] == 0 and not payload['historical_trial_counter_changed']
    assert intent['same_seed_tau_options_wall_budget'] and result['optimizer_runs'] == 2
    location = np.array(result['location'])
    np.testing.assert_allclose(location, logs.mean(axis=0), atol=2e-15, rtol=2e-15)
    data = gradient_data.prepare(packets(logs,np.ones_like(logs,bool)),plan['names'])
    summaries = {}
    for label in ('diagonal','full'):
        saved = result[label]; theta = np.array(saved['theta'])
        literal = gradient.evaluate(theta,location,data,plan['tau_test_only'])
        np.testing.assert_allclose(literal['J'],saved['J'],atol=2e-11,rtol=2e-11)
        np.testing.assert_allclose(literal['gradient'],saved['gradient'],atol=2e-9,rtol=2e-9)
        if label == 'diagonal':
            np.testing.assert_array_equal(theta[17:35],np.zeros(18))
            free = np.r_[np.arange(17),np.arange(35,len(theta))]
        else:
            free = np.arange(len(theta))
        norm = float(max(abs(literal['gradient'][free])))
        assert norm <= plan['options_test_only']['gtol']
        assert saved['status'] == 'CONVERGED' and saved['passed']
        np.testing.assert_allclose(norm,saved['free_gradient_inf'],atol=2e-9,rtol=2e-9)
        summaries[label] = dict(original_J=literal['J'],original_free_gradient_inf=norm,
                                iterations=saved['iterations'],objective_calls=saved['objective_calls'])
    expected = 'FULL' if summaries['full']['original_J'] < summaries['diagonal']['original_J'] else 'DIAGONAL'
    assert result['selected'] == expected == 'FULL'
    assert result['passed'] and result['selected_point_usable']
    assert not result['global_minimum_claimed'] and not result['local_minimum_claimed']
    return dict(passed=True,same_plan_fixture_options=True,original_failed_stress_preserved=True,
                endpoints=summaries,selected=expected,
                lower_past_J=summaries['diagonal']['original_J']-summaries['full']['original_J'],
                source_reads=0,optimizer_runs_in_review=0,historical_trials_changed=False)


if __name__ == '__main__':
    print(run())
