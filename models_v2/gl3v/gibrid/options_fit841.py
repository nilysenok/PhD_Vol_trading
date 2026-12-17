"""Pure policy wrapper. Actual caller must prove global54/all6 before any fit."""
import numpy as np
from .options_head841 import fit_rule


def fit(specification, ratio, *, global_precontrol_passed=False):
    if global_precontrol_passed is not True:
        raise ValueError('841_GLOBAL54_ALL6_REQUIRED_BEFORE_ANY_FIT')
    policy = str(specification['policy'])
    active = np.asarray(specification['active'], int)
    if policy not in ('COLD_LJ', 'A_ONLY', 'FULL'):
        raise ValueError('841_FROZEN_POLICY_REQUIRED')
    if (len(active) < 9) != (policy == 'COLD_LJ'):
        raise ValueError('841_ACTIVE_POLICY_MISMATCH')
    result = dict(policy=policy, active=active.copy(), parameters={},
        fitted={r:False for r in ('A', 'L', 'S')}, global_precontrol_passed=True)
    if policy == 'COLD_LJ':
        return result  # Do not evaluate/decode the supplied response at cold cuts.
    if policy == 'FULL' and (not bool(specification['geometry']['knots_valid']) or
            not np.array_equal(specification['rank'], [15, 1])):
        raise ValueError('841_FULL_POLICY_RANK_MISMATCH')
    response = ratio() if callable(ratio) else ratio
    rules = ('A',) if policy == 'A_ONLY' else ('A', 'L', 'S')
    for rule in rules:
        result['parameters'][rule] = fit_rule(specification, response, rule)
        result['fitted'][rule] = True
    return result
