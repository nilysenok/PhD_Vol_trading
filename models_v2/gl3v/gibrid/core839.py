"""Pure V2 private weekly-source head; no source/model/panel readers."""
import sys
import numpy as np
from .core838 import design as common_design
from .ordinary839 import moments, solve


def helmert(m):
    h = np.zeros((m, m-1))
    for k in range(1, m):
        h[:k, k-1] = 1./np.sqrt(k*(k+1))
        h[k, k-1] = -k/np.sqrt(k*(k+1))
    return h


def design(index, origin, z, c, q, active, rule):
    """Gather ACTIVE rows only; common basis is literally frozen R1 V."""
    if rule not in ('I', 'S'):
        raise ValueError('C is archived immutable V838; only I/S are fitted')
    base = common_design(index, origin, z, c, q, active, 'V')
    ids, take = base['ids'], base['take']
    m, n = len(ids), len(take)
    local = np.searchsorted(ids, index[take])
    h = helmert(m)
    mu, nu = np.full((17, 2), np.nan), np.full((17, 3), np.nan)
    for i in ids:
        rows = take[index[take] == i]
        mu[i], nu[i] = q[rows].mean(0), c[rows].mean(0)
    centered_c = c[take]-nu[index[take]]
    centered_q = (q[take]-mu[index[take]])/2.
    contrasts = h[local]
    a = 3*m
    k = a+m-1
    d = k+3*(m-1)
    shared = d+(2*(m-1) if rule == 'S' else 0)
    x = np.zeros((n, shared+6))
    x[:, :a] = base['x'][:, :a]
    x[:, a:k] = contrasts
    x[:, k:d] = np.einsum('nr,nj->nrj', contrasts, centered_c, optimize=False).reshape(n, -1)
    if rule == 'S':
        x[:, d:shared] = np.einsum('nr,nj->nrj', contrasts, centered_q, optimize=False).reshape(n, -1)
    x[:, shared:] = base['x'][:, a:]
    base.update(x=x, pen=np.r_[np.full(shared, 22./17.), np.full(6, 22.)],
                mu=mu, nu=nu, helmert=h, offsets=np.array([a, k, d, shared]), rule=rule)
    assert x.shape[1] == (7*m+2 if rule == 'I' else 9*m)
    return base


def rank_gate(matched, full):
    """One original augmented scale; valid rank failure is not an S optimum."""
    np.testing.assert_array_equal(matched['take'], full['take'])
    np.testing.assert_array_equal(matched['weights'], full['weights'])
    _, _, d, shared = full['offsets']
    wi = np.sqrt(full['weights'])[:, None]*matched['x']
    wd = np.sqrt(full['weights'])[:, None]*full['x'][:, d:shared]
    if not np.isfinite(wi).all() or not np.isfinite(wd).all():
        raise ValueError('nonfinite rank input: technical STOP')
    augmented = np.concatenate((wi, wd), axis=1)
    sa = np.linalg.svd(augmented, compute_uv=False)
    reference = float(sa[0])
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError('invalid original rank scale: technical STOP')
    tau = 1.e-12*reference
    u, si, _ = np.linalg.svd(wi, full_matrices=False)
    u = u[:, si > tau]
    projection = np.einsum('nr,rp->np', u, np.einsum('nr,np->rp', u, wd, optimize=False), optimize=False)
    sr = np.linalg.svd(wd-projection, compute_uv=False)
    rank = int((sr > tau).sum())
    return dict(passed=rank == wd.shape[1], rank=rank, required_rank=wd.shape[1],
        reference=reference, tolerance=tau, nuisance_rank=int((si > tau).sum()),
        augmented_rank=int((sa > tau).sum()), nuisance_singular_values=si,
        augmented_singular_values=sa, residual_singular_values=sr)


def unpack(beta, specification):
    beta = np.asarray(beta, float)  # issue uses float64 projection; exact Decimal beta is certified/exported
    ids, h = specification['ids'], specification['helmert']
    a, k, d, shared = specification['offsets']
    result = dict(beta=np.zeros((17, 3), dtype=beta.dtype), intercept=np.zeros(17, dtype=beta.dtype),
                  calendar=np.zeros((17, 3), dtype=beta.dtype), delta=np.zeros((17, 2), dtype=beta.dtype),
                  shared=np.asarray(beta[shared:]).copy(),
                  mu=specification['mu'].copy(), nu=specification['nu'].copy())
    result['beta'][ids] = beta[:a].reshape(-1, 3)
    result['intercept'][ids] = np.einsum('ir,r->i', h, beta[a:k], optimize=False)
    result['calendar'][ids] = np.einsum('ir,rj->ij', h, beta[k:d].reshape(-1, 3), optimize=False)
    if specification['rule'] == 'S':
        result['delta'][ids] = np.einsum('ir,rj->ij', h, beta[d:shared].reshape(-1, 2), optimize=False)
    return result


def predict(parameters, active, parent, z, c, q, q0, source_known, pathvalid, legacy_valid):
    """Single fitted I/S. K freezes only PRIVATE query q; common q is actual."""
    common_ready = source_known[:, None] & pathvalid & np.isfinite(parent) & (parent > 0)
    private_ready = common_ready & active[None, :] & legacy_valid & np.isfinite(z).all(2)
    eligible = common_ready & (~active[None, :] | private_ready) & (active.sum() >= 9)
    common_only = eligible & ~active[None, :]
    out = np.broadcast_to(parent, (2, *parent.shape)).copy()
    uncapped = np.full(out.shape, np.nan)
    capped = np.full(out.shape, np.nan)
    private_component = np.full(out.shape, np.nan)
    t, i = np.where(eligible)
    tp, ip = np.where(private_ready & eligible)
    common_basis = np.column_stack((np.ones(len(t)), c[t], q[t]))
    if not np.isfinite(common_basis).all():
        raise ValueError('eligible common source basis is unknown')
    common_value = np.einsum('np,p->n', common_basis, parameters['shared'], optimize=False)
    for j in range(2):
        uncapped[j, t, i] = common_value
        private_component[j, t, i] = 0.
        frozen_q = q[tp] if j == 0 else np.broadcast_to(q0, (len(tp), 2))
        private = (np.einsum('np,np->n', z[tp, ip], parameters['beta'][ip], optimize=False)
            + parameters['intercept'][ip]
            + np.einsum('np,np->n', c[tp]-parameters['nu'][ip], parameters['calendar'][ip], optimize=False)
            + np.einsum('np,np->n', (frozen_q-parameters['mu'][ip])/2., parameters['delta'][ip], optimize=False))
        if not np.isfinite(private).all():
            raise ValueError('ready active private basis is unknown')
        private_component[j, tp, ip] = private
        uncapped[j, tp, ip] += private
        capped[j, t, i] = np.clip(uncapped[j, t, i], -.5, .5)
        out[j, t, i] = parent[t, i]*np.exp(capped[j, t, i])
    structural = np.full(parent.shape, np.nan)
    structural[tp, ip] = np.einsum('np,np->n', parameters['delta'][ip], q[tp]-q0, optimize=False)/2.
    structural[common_only] = 0.
    return out, dict(common_ready=common_ready, private_ready=private_ready, eligible=eligible,
        common_only=common_only, fallback=~eligible, uncapped=uncapped, capped=capped,
        private_component=private_component, structural_delta_contrast=structural)


def self_test():
    rng = np.random.default_rng(8392)
    for m in (9, 17):
        active = np.arange(17) < m
        index = np.repeat(np.arange(m), 26)
        origin = np.concatenate([np.arange(26)+i for i in range(m)])
        z = rng.uniform(-1, 1, (len(index), 3))
        c, q = rng.uniform(0, 1, (len(index), 3)), rng.uniform(-1, 1, (len(index), 2))
        ii = design(index, origin, z, c, q, active, 'I')
        ss = design(index, origin, z, c, q, active, 'S')
        assert ii['x'].shape[1] == 7*m+2 and ss['x'].shape[1] == 9*m
        assert ss['D'] == 25+m and ss['D'] > 26
        assert rank_gate(ii, ss)['passed']
        base = common_design(index, origin, z, c, q, active, 'V')
        shared = ss['offsets'][-1]
        np.testing.assert_array_equal(np.c_[ss['x'][:, :3*m], ss['x'][:, shared:]], base['x'])
        rho = rng.lognormal(0, .3, len(index))
        for spec in (ii, ss):
            beta, cert = solve(spec['x'], rho, spec['weights'], spec['pen'])
            assert cert['gradient_inf'] <= 1.e-11
            neutral, _ = solve(spec['x'], np.ones(len(index)), spec['weights'], spec['pen'])
            np.testing.assert_array_equal(neutral, 0.)
            pars = unpack(beta, spec)
            for field in ('intercept', 'calendar', 'delta'):
                np.testing.assert_allclose(pars[field].sum(0), 0., atol=1.e-14)
            query_z = rng.uniform(-1, 1, (3, 17, 3)); query_z[:, m:] = np.nan
            query_z[0, 0] = np.nan
            valid = np.ones((3, 17), bool)
            predictions, details = predict(pars, active, np.ones((3, 17)), query_z,
                np.full((3, 3), .3), np.full((3, 2), .2), np.zeros(2),
                np.array([1, 0, 1], bool), valid, valid)
            np.testing.assert_array_equal(predictions[:, 1], 1.)
            np.testing.assert_array_equal(predictions[:, 0, 0], 1.)
            good = details['eligible']
            np.testing.assert_allclose((details['uncapped'][0]-details['uncapped'][1])[good],
                details['structural_delta_contrast'][good], atol=1.e-14)
            if spec['rule'] == 'I':
                np.testing.assert_array_equal(predictions[0], predictions[1])
        bad_q = 2*c[:, :2]-1
        bad = rank_gate(design(index, origin, z, c, bad_q, active, 'I'),
                        design(index, origin, z, c, bad_q, active, 'S'))
        assert not bad['passed'] and bad['rank'] == 0
    print('PASS: V2 asynchronous 65/81/121/153 ordinary, union-D, Helmert, anchored rank, private-only K, mixed masks')


if __name__ == '__main__':
    if '--self-test' not in sys.argv:
        raise SystemExit('pure core only: --self-test')
    self_test()
