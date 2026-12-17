"""Bounded invented-data solver audit; no second optimizer or source imports."""
from unittest.mock import patch
import numpy as np
from .gradient_reference import fixture, objective, gradient
from .gradient_primary_check import packets
from .solver_reference import spectral, eigen_loading
from models_v2.gl3v.gibrid.dynamic_joint_a import gradient_data
from models_v2.gl3v.gibrid.dynamic_joint_a import optimizer as solver
from models_v2.gl3v.gibrid.dynamic_joint_a import optimizer_start as start
from models_v2.gl3v.gibrid.dynamic_joint_a import optimizer_step as step

OPTIONS = dict(gtol=1e-6, maxiter=500, xrtol=0., c1=1e-4, c2=.9,
               certificate_atol=2e-6, certificate_rtol=1e-8)


def problem(n, days, seed):
    t, c, logs, known = fixture(n, days, seed)
    known[0] = True
    return logs, known, gradient_data.prepare(packets(logs, known), n)


def literal_solution(result, logs, known):
    location = result['location']; n = len(location)
    for label in ('diagonal', 'full'):
        value = result[label]
        np.testing.assert_allclose(value['J'], objective(value['theta'], location, logs, known, 1.37),
                                   atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(value['gradient'], gradient(value['theta'], location, logs, known, 1.37),
                                   atol=2e-9, rtol=2e-9)
        assert value['passed'] and value['free_gradient_inf'] <= OPTIONS['gtol']
        assert not value['global_minimum_claimed'] and not value['local_minimum_claimed']
    np.testing.assert_array_equal(result['diagonal']['theta'][n:2*n+1], np.zeros(n+1))
    expected = 'FULL' if result['full']['J'] < result['diagonal']['J'] else 'DIAGONAL'
    assert result['selected'] == expected and result['selected_J'] == result[expected.lower()]['J']
    assert result['optimizer_runs'] == 2 and result['selected_point_usable']


def run():
    logs, known, data = problem(3, 6, 9901)
    location = np.array([logs[:,i][known[:,i]].mean() for i in range(3)])
    np.testing.assert_allclose(start.location(data), location, atol=2e-15, rtol=2e-15)
    theta, details = start.full_start(np.zeros(19), data, location, 0, 6)
    loading, kappa, matrix, c0 = spectral(logs, known, location)
    np.testing.assert_allclose(theta[3:6], loading, atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(theta[6], kappa, atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(details['M'], matrix, atol=2e-15, rtol=2e-15)
    # Exact repeated ±eigenvalue and eigenspace projection test.
    matrix = np.array([[0.,1.,0.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.],[0.,0.,1.,0.]])
    rho, direction = start.spectral(matrix); expected, expected_rho = eigen_loading(matrix)
    assert rho == expected_rho
    np.testing.assert_allclose(np.sqrt(abs(rho))*direction, expected, atol=2e-15, rtol=0)
    hole = gradient_data.prepare([(0,[(0,'POSITIVE',np.exp(1.)),(1,'POSITIVE',np.exp(2.))]),
                                  (2,[(0,'POSITIVE',np.exp(3.)),(1,'POSITIVE',np.exp(4.))])],2)
    hole_theta, hole_info = start.full_start(np.zeros(12),hole,np.array([2.,3.]),0,3)
    assert not hole_theta[2:5].any() and not hole_info['C1'].any()
    # Literal winner selection unit cases, no additional optimizer executions.
    for full_j, full_pass, winner in ((1.,True,'FULL'),(2.,True,'DIAGONAL'),(1.,False,'FULL')):
        diagonal = dict(theta=np.zeros(19),J=2.,passed=True)
        full = dict(theta=np.zeros(19),J=full_j,passed=full_pass)
        with patch.object(solver,'once',side_effect=[diagonal,full]) as fake:
            selected = solver.solve(data,0,6,1.37,OPTIONS)
        assert fake.call_count == 2 and selected['selected'] == winner
        assert selected['passed'] == full_pass and selected['selected_point_usable'] == full_pass
    summaries = []
    for n, days, seed in ((1, 8, 1931), (3, 8, 9921)):
        x, mask, prepared = problem(n, days, seed)
        result = solver.solve(prepared, 0, days, 1.37, OPTIONS)
        assert result['passed'], result
        literal_solution(result, x, mask)
        summaries.append(dict(names=n, winner=result['selected'],
                              diagonal_iterations=result['diagonal']['iterations'],
                              full_iterations=result['full']['iterations']))
    # Explicit bounded resource stops are reported, never claimed as usable fits.
    x, mask, prepared = problem(17, 3, 1932)
    capped = solver.solve(prepared, 0, 3, 1.37, dict(OPTIONS, maxiter=1))
    assert not capped['passed'] and capped['status'] == 'DIAGONAL_FAILED'
    assert capped['diagonal']['status'] == 'MAXITER' and capped['optimizer_runs'] == 1
    zero = solver.solve(data, 0, 6, 1.37, dict(OPTIONS, maxiter=0))
    assert not zero['passed'] and zero['diagonal']['status'] == 'MAXITER'
    with patch.object(step, 'evaluate', side_effect=ArithmeticError('invented nonfinite trial')):
        failure = solver.solve(data, 0, 6, 1.37, OPTIONS)
    assert not failure['passed'] and failure['diagonal']['status'] == 'CERTIFICATE_FAILURE'
    # Future data and malformed caps fail before any optimizer invocation.
    with patch.object(solver, 'once', side_effect=AssertionError('optimizer must not run')):
        for kwargs in (dict(domain_start=0, cut=5, tau=1.37, options=OPTIONS),
                       dict(domain_start=0, cut=6, tau=float('nan'), options=OPTIONS),
                       dict(domain_start=0, cut=6, tau=1.37, options=dict(OPTIONS,maxiter=True))):
            try: solver.solve(data, **kwargs)
            except ValueError: pass
            else: raise AssertionError('invalid domain/options accepted')
    return dict(passed=True, solutions=summaries, n17_resource_status=capped['diagonal']['status'],
                original_J_atol_rtol=2e-11, original_gradient_atol_rtol=2e-9,
                tau='invented explicit 1.37', actual_source_reads=0,
                historical_fits=0, independent_optimizer_grid=False)


if __name__ == '__main__':
    print(run())
