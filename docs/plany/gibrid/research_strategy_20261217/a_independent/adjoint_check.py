"""Synthetic S-only adjoint parity, including the preserved failing endpoint."""
import ast
from pathlib import Path
import numpy as np
from .gradient_reference import fixture, objective, gradient
from .gradient_primary_check import packets
from .failure_check import load
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient_data
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient as forward
from models_v2.gl3v.gibrid.dynamic_joint_a import innovation_adjoint as adjoint


def compare(t, c, logs, known, tau, selected=None):
    raw = packets(logs, known)
    if selected is not None:
        raw = [raw[d] for d in selected]
    data = gradient_data.prepare(raw, len(c))
    result = adjoint.evaluate(t, c, data, tau)
    expected = gradient(t, c, logs, known, tau)
    np.testing.assert_allclose(result['J'], objective(t, c, logs, known, tau),
                               atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(result['gradient'], expected, atol=2e-9, rtol=2e-9)
    old = forward.evaluate(t, c, data, tau)
    np.testing.assert_allclose(result['mean'], old['mean'], atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(result['covariance'], old['covariance'], atol=2e-11, rtol=2e-11)
    assert result['state_kind'] == 'FINAL_FILTER_NOT_SMOOTHER'
    assert result['backend'] == 'INNOVATION_ADJOINT_S_ONLY'
    assert not result['R_inverse_used'] and not result['Q_inverse_used']
    return result, float(np.max(abs(result['gradient']-expected)))


def run():
    code = Path(adjoint.__file__).parent
    for old,new,name in (('optimizer_step.py','adjoint_optimizer_step.py','once'),
                         ('optimizer.py','adjoint_optimizer.py','solve')):
        def body(path):
            return next(x for x in ast.parse((code/path).read_text()).body
                        if isinstance(x,ast.FunctionDef) and x.name == name)
        assert ast.dump(body(old)) == ast.dump(body(new))
    maximum = 0.; count = 0
    for n, days, seed in ((1,4,1921),(3,4,7821),(17,3,5247),(17,6,3812)):
        t,c,logs,known = fixture(n,days,seed); selected = None
        if days == 6:
            known[[1,3,4]] = False; selected = [0,2,5]
        elif n == 3:
            known[1] = False
        result,error = compare(t,c,logs,known,1.37,selected)
        maximum = max(maximum,error); count += len(t)
        units = np.linspace(-1.,1.,n)
        shifted,_ = compare(t,c+units,logs+units,known,1.37,selected)
        np.testing.assert_allclose(shifted['gradient'],result['gradient'],atol=2e-9,rtol=2e-9)
        if n == 3:
            null = t.copy();null[n:2*n] = 0.;null[2*n] = 0.
            value,_ = compare(null,c,logs,known,1.37)
            np.testing.assert_array_equal(value['gradient'][n:2*n],np.zeros(n))
            empty = gradient_data.prepare(packets(logs,np.zeros_like(known)),n)
            value = adjoint.evaluate(t,c,empty,1.37)
            np.testing.assert_allclose(value['gradient'],t/1.37**2,atol=2e-11,rtol=2e-11)
    # SAME original failed theta, no optimizer or new fit.
    plan,t,c,logs,saved = load(); known = np.ones_like(logs,bool)
    data = gradient_data.prepare(packets(logs,known),len(c));tau = plan['tau_test_only']
    corrected = adjoint.evaluate(t,c,data,tau); old = forward.evaluate(t,c,data,tau)
    np.testing.assert_allclose(corrected['J'],old['J'],atol=2e-11,rtol=2e-11)
    np.testing.assert_allclose(corrected['gradient'],old['gradient'],atol=2e-9,rtol=2e-9)
    np.testing.assert_allclose(corrected['mean'],old['mean'],atol=2e-11,rtol=2e-11)
    np.testing.assert_allclose(corrected['covariance'],old['covariance'],atol=2e-11,rtol=2e-11)
    assert saved['result']['diagonal']['status'] == 'ORIGINAL_CERTIFICATE_MISMATCH'
    _,short_error = compare(t,c,logs[:3],known[:3],tau)
    # Different future buffer does not enter the same prepared past gradient.
    poison = np.r_[logs,np.full((1,len(c)),1e99)]
    same = gradient_data.prepare(packets(poison[:len(logs)],known),len(c))
    np.testing.assert_array_equal(adjoint.evaluate(t,c,same,tau)['gradient'],corrected['gradient'])
    return dict(passed=True, regular_direct_mvn_coordinates=count,
                regular_direct_mvn_max_abs=maximum, failed_endpoint_coordinates=len(t),
                failed_endpoint_adjoint_forward_max_abs=float(max(abs(corrected['gradient']-old['gradient']))),
                failed_endpoint_short_complex_max_abs=short_error,
                original_failed_attempt_preserved=True, source_reads=0,optimizer_runs=0)


if __name__ == '__main__':
    print(run())
