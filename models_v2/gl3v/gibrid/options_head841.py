"""Pure original A/L/S dense HEAD problem and decoded coefficients; no readers."""
import numpy as np
from decimal import Decimal, localcontext
from .options_objective841 import Problem, CONTEXT, decimal_array
from .options_solve841 import solve

RULES = ('A', 'L', 'S')


def penalty_decimal(m, matrix, rule):
    if rule not in RULES or not isinstance(m, (int, np.integer)) or not 1 <= m <= 17:
        raise ValueError('841_DENSE_HEAD_RULE_OR_ACTIVE_COUNT')
    p = 3*m+{'A': 5, 'L': 20, 'S': 21}[rule]
    result = np.full((p, p), Decimal(0), dtype=object)
    with localcontext(CONTEXT):
        for i in range(p): result[i, i] = Decimal(22)/17 if i < 3*m else Decimal(22)
    if rule != 'A':
        matrix = np.asarray(matrix, float)
        if matrix.shape != (15, 15) or not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
            raise ValueError('841_ORIGINAL_DENSE_GEOMETRY')
        with localcontext(CONTEXT):
            result[3*m+5:3*m+20, 3*m+5:3*m+20] = Decimal(22)*decimal_array(matrix)
    return result


def penalty(m, matrix, rule):
    return np.asarray(penalty_decimal(m, matrix, rule), float)


def prepare(specification, rule):
    active = np.asarray(specification['active'], int)
    if len(set(active.tolist())) != len(active) or np.any((active < 0) | (active >= 17)):
        raise ValueError('841_ACTIVE_IDS')
    a = np.asarray(specification['XA'], float)
    m = len(active); g = specification['geometry']
    if a.ndim != 2 or a.shape[1] != 3*m+5:
        raise ValueError('841_ORIGINAL_XA_SCHEMA')
    q, u = np.asarray(specification['Xq']), np.asarray(specification['source_u'])
    x = a.copy()
    if rule != 'A':
        if q.shape != (len(a), 15):
            raise ValueError('841_FIXED15_LEVEL_COLUMNS')
        x = np.column_stack((x, q))
    if rule == 'S':
        if u.shape != (len(a),):
            raise ValueError('841_FIXED1_SHAPE_COLUMN')
        x = np.column_stack((x, u))
    matrix = g.get('M')
    original_penalty = penalty_decimal(m, matrix, rule)
    hpen = np.asarray(original_penalty, float)
    transform = np.eye(x.shape[1]); chol = np.empty((0, 0)); residual = 0.
    if rule != 'A':
        chol = np.linalg.cholesky(matrix)
        inverse_r = np.linalg.solve(chol.T, np.eye(15))
        transform[3*m+5:3*m+20, 3*m+5:3*m+20] = inverse_r
        reconstruction = np.einsum('ik,jk->ij', chol, chol, optimize=False)
        residual = float(np.max(abs(reconstruction-matrix)))
    return dict(x=x, weights=np.asarray(g['weights'], float), penalty=hpen, original_penalty=original_penalty, transform=transform,
        active=active.copy(), rule=rule, preconditioner_cholesky=chol,
        preconditioner_residual_abs=residual,
        preconditioner_residual_rel=residual/max(1., float(np.max(abs(matrix)))) if rule != 'A' else 0.)


def unpack(beta, active, rule):
    p = 3*len(active)+{'A': 5, 'L': 20, 'S': 21}[rule]
    projected = np.asarray(beta, float)
    if projected.shape != (p,) or not np.isfinite(projected).all():
        raise ValueError('841_DECODED_ORIGINAL_COEFFICIENTS')
    private = np.zeros((17, 3))
    private[active] = projected[:3*len(active)].reshape(len(active), 3)
    return private, projected[3*len(active):].copy()


def fit_rule(specification, response, rule):
    design = prepare(specification, rule)
    y, lj = np.asarray(response['Y'], float), np.asarray(response['LJ'], float)
    if y.shape != (len(design['x']),) or lj.shape != y.shape or not (np.isfinite(y).all() and np.isfinite(lj).all()) or (y <= 0).any() or (lj <= 0).any():
        raise ValueError('841_SELECTED_NATIVE_Y_LJ_DOMAIN')
    with localcontext(CONTEXT):
        ratio = decimal_array(y)/decimal_array(lj)
    g = specification['geometry']
    problem = Problem(design['x'], ratio, design['weights'], design['penalty'],
        original_penalty=design['original_penalty'], weight_num=g['weight_num'], weight_den=g['weight_den'])
    beta, certificate = solve(problem, design['transform'])
    # These are the authoritative Decimal40 coordinates, not rounded whitened ones.
    encoded = np.array([format(v, 'E') for v in beta], dtype='U96')
    private, shared = unpack(beta, design['active'], rule)
    return dict(beta_decimal=encoded, beta_decimal_precision=np.array(40),
        private=private, shared=shared, certificate=certificate, original_design=design['x'],
        original_penalty_hessian=design['penalty'], weights=design['weights'],
        original_penalty_decimal=np.array([[format(v, 'E') for v in row] for row in design['original_penalty']]),
        weight_num=np.asarray(g['weight_num']).copy(), weight_den=np.asarray(g['weight_den']).copy(),
        original_rho_decimal=np.array([format(v, 'E') for v in problem.rd]),
        original_weights_decimal=np.array([format(v, 'E') for v in problem.wd]),
        preconditioner=design['transform'], preconditioner_cholesky=design['preconditioner_cholesky'],
        preconditioner_residual_abs=design['preconditioner_residual_abs'],
        preconditioner_residual_rel=design['preconditioner_residual_rel'])
