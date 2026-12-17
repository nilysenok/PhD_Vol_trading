"""Same frozen attribution algebra; three short contractions use math.fsum."""
import numpy as np
from ..deep_840_A1.attribution import cap_split, policy_zero
from .maths import row_dot


def head_components(head, features, split, index):
    x, index = np.asarray(features), np.asarray(index, int)
    private, shared = np.asarray(head['S_private']), np.asarray(head['S_shared'])
    if x.shape != index.shape+(3,) or shared.shape != (4,):
        raise ValueError('S_HEAD_COMPONENT_SCHEMA')
    stationary, residual = split['stationary'], split['residual']
    np.testing.assert_allclose(x[..., 1:], stationary+residual, atol=2.e-16, rtol=0.)
    base = private[index]+shared[0]+row_dot(x[..., :2], shared[1:3])
    result = cap_split(base, shared[3]*stationary[..., 1], shared[3]*residual[..., 1])
    result.update(base=base, gamma_H_stationary=shared[2]*stationary[..., 0],
        gamma_H_residual=shared[2]*residual[..., 0],
        gamma_S_stationary=shared[3]*stationary[..., 1],
        gamma_S_residual=shared[3]*residual[..., 1])
    return result


def refit_components(head, x, index):
    sp, ss = np.asarray(head['S_private']), np.asarray(head['S_shared'])
    hp, hs = np.asarray(head['H_private']), np.asarray(head['H_shared'])
    private = sp[index]-hp[index]
    common = np.full(np.shape(index), ss[0]-hs[0])
    c, h, s = x[..., 0]*(ss[1]-hs[1]), x[..., 1]*(ss[2]-hs[2]), x[..., 2]*ss[3]
    raw_h = hp[index]+hs[0]+row_dot(x[..., :2], hs[1:])
    raw_s = sp[index]+ss[0]+row_dot(x, ss[1:])
    total = private+common+c+h+s
    np.testing.assert_allclose(total, raw_s-raw_h, atol=1.e-12, rtol=0.)
    actual = np.clip(raw_s, -.5, .5)-np.clip(raw_h, -.5, .5)
    return dict(private=private, common=common, gamma_C_change=c, gamma_H_change=h,
                gamma_S=s, raw_total=total, cap_residual=actual-total, actual=actual)
