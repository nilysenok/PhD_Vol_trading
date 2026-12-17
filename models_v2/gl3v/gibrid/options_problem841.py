"""Target-free841 active measure, full-private rank and cut-causal policy."""
import numpy as np
from . import options_geometry841 as geometry


def project_rank(old, new, weight, tolerance):
    a, b = old*np.sqrt(weight)[:, None], new*np.sqrt(weight)[:, None]
    u, singular, _ = np.linalg.svd(a, full_matrices=False)
    kept = u[:, singular > tolerance]
    projection = np.einsum('ik,kj->ij', kept,
        np.einsum('ki,kj->ij', kept, b, optimize=False), optimize=False)
    residual = b-projection
    spectrum = np.linalg.svd(residual, compute_uv=False)
    return int((spectrum > tolerance).sum()), singular, spectrum


def prepare(s, v, index, z, path, known, source_date, exact_ratio, coordinates, calendar, cut):
    index = np.asarray(index, int)
    if np.any((index < 0) | (index >= 17)) or z.shape != (len(index), 3):
        raise ValueError('841_NATIVE_SCHEMA')
    if len(index) and not ((s < v[:, 0]) & (v[:, 0] < v[:, 1]) & (v[:, 1] < v[:, 2]) & (v[:, 2] < cut)).all():
        raise ValueError('841_NATIVE_JOINT_MATURITY')
    eligible = np.asarray(path, bool) & np.asarray(known, bool)
    counts = np.bincount(index[eligible], minlength=17)
    updates, shapes = np.zeros(17, int), np.zeros(17, int)
    for i in range(17):
        take = eligible & (index == i)
        updates[i] = len(np.unique(source_date[take]))
        shapes[i] = len(set(exact_ratio[take]))
    active = (counts >= 22) & (updates >= 22) & (shapes >= 11)
    take = np.flatnonzero(eligible & active[index])
    out = dict(counts=counts, updates=updates, shapes=shapes, active=np.flatnonzero(active),
               selected=eligible & active[index], take=take, policy=np.array('COLD_LJ'),
               rank=np.zeros(2, int), potential=np.array(False))
    if active.sum() < 9: return out
    g = geometry.prefix(s, index, coordinates, calendar, take, counts)
    cc, level, u = geometry.transform(g, coordinates[take], calendar[take])
    ids = np.flatnonzero(active)
    private = np.zeros((len(take), 3*len(ids)))
    for local, i in enumerate(ids):
        rows = np.flatnonzero(index[take] == i)
        private[rows, 3*local:3*local+3] = z[take[rows]]
    xa = np.column_stack((private, np.ones(len(take)), cc))
    if not np.isfinite(xa).all(): raise ValueError('841_OLD_PRIVATE_NUISANCE_NONFINITE')
    out.update(geometry=g, XA=xa, source_u=u, Xq=level, policy=np.array('A_ONLY'))
    if not bool(g['knots_valid']): return out
    xl = np.column_stack((xa, level)); xs = np.column_stack((xl, u))
    full = np.linalg.svd(xs*np.sqrt(g['weights'])[:, None], compute_uv=False)
    scale = full[0] if len(full) else 0.
    if not np.isfinite(scale) or scale <= 0: raise ArithmeticError('841_ANCHORED_SCALE')
    tolerance = 1e-12*scale
    rl, na, nl = project_rank(xa, level, g['weights'], tolerance)
    rs, ns, ss = project_rank(xl, u[:, None], g['weights'], tolerance)
    out.update(rank=np.array([rl, rs]), full_spectrum=full, reference=np.array(scale), tau=np.array(tolerance),
               nuisance_A=na, residual_level=nl, nuisance_L=ns, residual_shape=ss)
    # Preconditioner only; original M/design exported and remain authoritative.
    try:
        chol = np.linalg.cholesky(g['M'])
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError('841_INVALID_DENSE_PENALTY') from exc
    out['preconditioner_cholesky'] = chol
    if rl == 15 and rs == 1:
        out['policy'] = np.array('FULL')
    return out


def query_support(specification, source_u, pair_known, pathvalid, legacy_valid, z, parent):
    active = np.zeros(17, bool); active[specification['active']] = True
    if parent.ndim != 2 or parent.shape[1] != 17 or z.shape != parent.shape+(3,):
        raise ValueError('841_QUERY_SCHEMA')
    common = pair_known[:, None] & pathvalid & np.isfinite(parent) & (parent > 0)
    ready = common.copy()
    ready[:, active] &= legacy_valid[:, active] & np.isfinite(z[:, active]).all(axis=2)
    counts = np.zeros(17, int)
    for i in np.flatnonzero(active):
        counts[i] = (ready[:, i] & np.isfinite(source_u) & (abs(source_u) > 1e-12)).sum()
    potential = str(specification['policy']) == 'FULL' and (counts[active] >= 22).sum() >= 9
    return dict(query_common_ready=common, query_joint_ready=ready,
                query_potential_counts=counts, potential=np.array(potential))
