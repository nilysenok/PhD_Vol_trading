"""Pure algebraic head/cap attribution; no counterfactual forecast scoring."""
import numpy as np


def cap_split(base, stationary, residual):
    base, stationary, residual = np.broadcast_arrays(base, stationary, residual)
    if not all(np.isfinite(a).all() for a in (base, stationary, residual)):
        raise ValueError('FINITE_RAW_HEAD_COMPONENTS')
    start = np.clip(base, -.5, .5)
    middle = np.clip(base+stationary, -.5, .5)
    end = np.clip(base+stationary+residual, -.5, .5)
    level, age = middle-start, end-middle
    np.testing.assert_allclose(level+age, end-start, atol=2.e-16, rtol=0.)
    return dict(stationary=level, residual=age, actual=end-start,
                uncapped_stationary=stationary, uncapped_residual=residual)


def head_components(head, features, split, index):
    """FULL fitted S only; COLD/C_ONLY callers must use policy_zero instead."""
    x, index = np.asarray(features), np.asarray(index, int)
    private, shared = np.asarray(head['S_private']), np.asarray(head['S_shared'])
    if x.shape != index.shape+(3,) or shared.shape != (4,):
        raise ValueError('S_HEAD_COMPONENT_SCHEMA')
    stationary, residual = split['stationary'], split['residual']
    np.testing.assert_allclose(x[..., 1:], stationary+residual, atol=2.e-16, rtol=0.)
    base = private[index]+shared[0]+x[..., :2] @ shared[1:3]
    result = cap_split(base, shared[3]*stationary[..., 1], shared[3]*residual[..., 1])
    result.update(base=base, gamma_H_stationary=shared[2]*stationary[..., 0],
        gamma_H_residual=shared[2]*residual[..., 0],
        gamma_S_stationary=shared[3]*stationary[..., 1],
        gamma_S_residual=shared[3]*residual[..., 1])
    return result


def refit_components(head, x, index):
    """S/H is a refit contrast, with nuisance changes retained explicitly."""
    sp, ss = np.asarray(head['S_private']), np.asarray(head['S_shared'])
    hp, hs = np.asarray(head['H_private']), np.asarray(head['H_shared'])
    private = sp[index]-hp[index]
    common = np.full(np.shape(index), ss[0]-hs[0])
    c, h, s = x[..., 0]*(ss[1]-hs[1]), x[..., 1]*(ss[2]-hs[2]), x[..., 2]*ss[3]
    raw_h = hp[index]+hs[0]+x[..., :2] @ hs[1:]
    raw_s = sp[index]+ss[0]+x @ ss[1:]
    total = private+common+c+h+s
    np.testing.assert_allclose(total, raw_s-raw_h, atol=1.e-12, rtol=0.)
    actual = np.clip(raw_s, -.5, .5)-np.clip(raw_h, -.5, .5)
    return dict(private=private, common=common, gamma_C_change=c, gamma_H_change=h,
                gamma_S=s, raw_total=total, cap_residual=actual-total, actual=actual)


def policy_zero(shape, policy):
    if policy not in ('COLD_LJ', 'C_ONLY'):
        raise ValueError('EXPECTED_UNFITTED_HS_POLICY')
    return dict(policy=policy, fitted_HS=False, actual=np.zeros(shape),
                reason='No unrestricted S/H coefficients exist under this policy')
