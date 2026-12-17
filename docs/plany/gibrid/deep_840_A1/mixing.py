"""Pure frozen terminal occupation diagnostics, never a new forecast rule."""
import numpy as np


def terminal(audit, states, pi, ell, h):
    states, pi, ell = np.asarray(states), np.asarray(pi), np.asarray(ell)
    if h not in (1, 5, 22) or states.shape != (len(pi), 2) or ell.shape != pi.shape:
        raise ValueError('FIXED_H_STATE_SCHEMA')
    if not np.isin(states[:, 0], (0, 1)).all() or not np.isin(states[:, 1], np.arange(1, 12)).all():
        raise ValueError('KNOWN_CURRENT_STATE_REQUIRED')
    if not np.isfinite(pi).all() or (pi < 0).any() or (pi > 1).any():
        raise ValueError('FROZEN_PRESENCE_BRIDGE_REQUIRED')
    if not np.isfinite(ell).all() or (ell <= 0).any():
        raise ValueError('POSITIVE_CUT_FIXED_ELL_REQUIRED')
    index = states[:, 0]*11+states[:, 1]-1
    p0 = np.eye(22)[index]
    distributions, finite, distance = [], [], []
    for rule in range(3):
        p, r = audit['p'][rule], audit['r'][rule]
        start = (1-pi[:, None])*p0+pi[:, None]*np.einsum('ni,ij->nj', p0, p, optimize=False)
        law = start
        for _ in range(h-1):
            law = np.einsum('ni,ij->nj', law, p, optimize=False)
        np.testing.assert_allclose(law.sum(1), 1., atol=1.e-12, rtol=0.)
        distributions.append(law)
        finite.append(ell*np.einsum('ni,i->n', law, r.sum(1), optimize=False))
        distance.append(.5*abs(law-audit['v'][rule]).sum(1))
    finite = np.array(finite).T
    limit = ell[:, None]*audit['level']
    return dict(terminal_distribution=np.moveaxis(np.array(distributions), 0, 1),
                terminal_TV=np.array(distance).T, issued_formula=finite,
                stationary_level=limit, relative_reward_residual=(finite-limit)/limit,
                h=h, observation_state=states.copy(), presence_pi=pi.copy())
