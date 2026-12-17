"""Original-coordinate dense ordinary objective/FULL gradient, Decimal40."""
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
import math
import numpy as np

PRECISION = 40
CONTEXT = Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)


def decimal(value):
    return value if isinstance(value, Decimal) else Decimal.from_float(float(value))


def decimal_array(value):
    a = np.asarray(value)
    return np.array([decimal(v) for v in a.flat], dtype=object).reshape(a.shape)


def product(x, y):
    if len(x) != len(y):
        raise ValueError('841_SCALAR_PRODUCT_LENGTH')
    return math.fsum(float(a)*float(b) for a, b in zip(x, y))


class Problem:
    """Immutable input geometry; no whitened objective is authoritative."""
    def __init__(self, x, ratio, weights, penalty, *, original_penalty=None, weight_num=None, weight_den=None):
        self.x, self.ratio, self.weights, self.penalty = [np.asarray(a, float).copy()
            for a in (x, ratio, weights, penalty)]
        n, p = self.x.shape
        if self.ratio.shape != (n,) or self.weights.shape != (n,) or self.penalty.shape != (p, p) or not n or not p:
            raise ValueError('841_ORIGINAL_PROBLEM_SHAPE')
        if not all(np.isfinite(a).all() for a in (self.x, self.ratio, self.weights, self.penalty)):
            raise ValueError('841_ORIGINAL_PROBLEM_NONFINITE')
        if (self.ratio <= 0).any() or (self.weights <= 0).any():
            raise ValueError('841_ORIGINAL_POSITIVE_RESPONSE_WEIGHT')
        if not np.array_equal(self.penalty, self.penalty.T):
            raise ValueError('841_ORIGINAL_PENALTY_NOT_SYMMETRIC')
        np.linalg.cholesky(self.penalty)
        self.xd, self.rd = decimal_array(self.x), decimal_array(ratio)
        self.pd = decimal_array(self.penalty if original_penalty is None else original_penalty)
        self.wd = decimal_array(self.weights)
        if (weight_num is None) != (weight_den is None):
            raise ValueError('841_EXACT_WEIGHT_PAIR_REQUIRED')
        if weight_num is not None:
            if len(weight_num) != n or len(weight_den) != n:
                raise ValueError('841_EXACT_WEIGHT_LENGTH')
            with localcontext(CONTEXT):
                self.wd = np.array([Decimal(str(a))/Decimal(str(b)) for a, b in zip(weight_num, weight_den)], dtype=object)
            if not np.array_equal(np.asarray(self.wd, float), self.weights):
                raise ValueError('841_FLOAT_WEIGHT_PROJECTION_DIFFERS')
        if self.pd.shape != self.penalty.shape or not np.array_equal(self.pd, self.pd.T):
            raise ValueError('841_ORIGINAL_DECIMAL_PENALTY_SCHEMA')
        if not np.array_equal(np.asarray(self.pd, float), self.penalty):
            raise ValueError('841_FLOAT_PENALTY_PROJECTION_DIFFERS')
        if any(not v.is_finite() or v <= 0 for v in self.rd) or any(not v.is_finite() or v <= 0 for v in self.wd):
            raise ValueError('841_ORIGINAL_DECIMAL_RESPONSE_WEIGHT_DOMAIN')

    def original(self, beta, hessian=True):
        """Accumulate raw J, J-J(0), penalty and every gradient coordinate directly."""
        beta = decimal_array(beta)
        if beta.shape != (self.x.shape[1],) or any(not v.is_finite() for v in beta):
            raise ValueError('841_ORIGINAL_BETA_SCHEMA')
        with localcontext(CONTEXT):
            try:
                eta = [sum((a*b for a, b in zip(row, beta)), Decimal(0)) for row in self.xd]
                t = [r*(-b).exp() for r, b in zip(self.rd, eta)]
                pb = [sum((a*b for a, b in zip(row, beta)), Decimal(0)) for row in self.pd]
                penalty = sum((a*b for a, b in zip(beta, pb)), Decimal(0))/2
                raw = sum((w*(v+b) for w, v, b in zip(self.wd, t, eta)), Decimal(0))+penalty
                delta = sum((w*(v-r+b) for w, v, r, b in zip(self.wd, t, self.rd, eta)), Decimal(0))+penalty
                g = [sum((w*a*(1-v) for w, a, v in zip(self.wd, column, t)), Decimal(0))+regularizer
                     for column, regularizer in zip(self.xd.T, pb)]
                tw = np.array([float(w*v) for w, v in zip(self.wd, t)])
                gradient = np.array([float(v) for v in g])
                curvature = (np.einsum('ni,n,nj->ij', self.x, tw, self.x, optimize=False)
                             + self.penalty) if hessian else None
            except (ArithmeticError, OverflowError):
                return None
        if not all(np.isfinite(a).all() for a in (tw, gradient)) or not raw.is_finite() or not math.isfinite(float(raw)):
            return None
        if hessian and not np.isfinite(curvature).all():
            return None
        return dict(objective_decimal=raw, delta_decimal=delta, penalty_decimal=penalty,
            raw=float(raw), delta=float(delta), penalty=float(penalty),
            gradient=gradient, gradient_decimal=np.array(g, dtype=object), hessian=curvature)

    def floating(self, beta):
        eta = np.einsum('ni,i->n', self.x, beta, optimize=False)
        try:
            t = np.array([float(r)*math.exp(-float(b)) for r, b in zip(self.ratio, eta)])
            tw = self.weights*t
            pb = np.einsum('ij,j->i', self.penalty, beta, optimize=False)
            gradient = np.einsum('ni,n->i', self.x, self.weights*(1-t), optimize=False)+pb
            hessian = np.einsum('ni,n,nj->ij', self.x, tw, self.x, optimize=False)+self.penalty
            raw = math.fsum(float(w)*(float(v)+float(b)) for w, v, b in zip(self.weights, t, eta))+.5*product(beta, pb)
        except (ArithmeticError, OverflowError):
            return None
        if not all(np.isfinite(a).all() for a in (eta, t, gradient, hessian)) or not math.isfinite(raw):
            return None
        return dict(raw=raw, gradient=gradient, hessian=hessian)
