"""Numerically resolved columns only. No inputs, fit selection or backfills."""
from datetime import datetime, time
import numpy as np

if __package__:
    from . import conditional as c
    from .observed import _mask
else:
    import conditional as c
    from observed import _mask


# A fixed conditioning criterion. Nothing depends on test values or success.
TOL = np.sqrt(np.finfo(np.float64).eps)


def standard(train, test, polynomial=False):
    """Use nonzero training support and a relative floor on resolution."""
    a,b = np.asarray(train, dtype=float), np.asarray(test, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or not len(a) or a.shape[1] != b.shape[1]:
        raise ValueError('column shape')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite column')
    # Drop exact constants before computing the scale. In the first pass preserve
    # units: tiny values near zero can be meaningful. Products are dimensionless.
    varying = np.ptp(a,axis=0)>0
    a,b = a[:,varying],b[:,varying]
    peak = np.max(np.abs(a),axis=0)
    if polynomial:
        peak = np.maximum(1.,peak)
    threshold = TOL * peak
    shift,scale = a.mean(axis=0),a.std(axis=0)
    if not np.isfinite(shift).all() or not np.isfinite(scale).all():
        raise ArithmeticError('scale')
    keep = scale > threshold
    return tuple((v[:,keep]-shift[keep])/scale[keep] for v in (a,b))


def innovation(a,b,z,u):
    """Observed rows only. Discard numerically unresolved singular directions."""
    d = np.column_stack((np.ones(len(a)),a))
    e = np.column_stack((np.ones(len(b)),b))
    coef = np.linalg.lstsq(d,z,rcond=TOL)[0]
    past,future = z-c._product(d,coef),u-c._product(e,coef)
    keep = past.std(axis=0) > TOL * np.maximum(1.,np.max(np.abs(z),axis=0))
    v,w = standard(past[:,keep],future[:,keep],polynomial=True)
    if np.any(np.abs(c._product(d.T,v)/len(a))>1.e-7):
        raise ArithmeticError('unstable projection')
    return v,w


def predict(train, test, observed_train, observed_test, penalty=1., quadratic=True):
    """Call on one predetermined prediction period. No split choice or access to files.

    Both base designs must already contain the availability flag as a feature.
    As in conditional, the training cutoff is the start of the first test day.
    A stricter start-of-month cutoff is enforced by the caller when applicable.
    """
    train, test = list(train), list(test)
    if not train or not test or not c._number(penalty) or penalty <= 0 or type(quadratic) is not bool:
        raise ValueError("need a fixed penalty and two nonempty samples")
    c._validate(train + test)
    cutoff = datetime.combine(min(r.day for r in test), time.min, tzinfo=c.CLOCK)
    if any(r.known >= cutoff for r in train):
        raise ValueError("previous outcomes not settled before test")
    old, new = _mask(train, observed_train), _mask(test, observed_test)
    train_x, test_x = c._features(train, "x"), c._features(test, "x")
    if not np.any((train_x == old[:, None]).all(0) & (test_x == new[:, None]).all(0)):
        raise ValueError("availability must also enter the baseline")
    y = c._features(train, "gross")
    x, xt = standard(train_x, test_x)
    z, zt = standard(c._features(train, "z"), c._features(test, "z"))
    models, counts = {}, {}

    def add(base, extra, a, b):
        fitted, models[base] = c._ridge(a, b, y, penalty)
        counts[base], counts[extra] = a.shape[1], 0
        models[extra] = models[base].copy()
        if not (old.any() and new.any()):
            return
        # The projection and its standardisation have the SAME observed support.
        v, w = innovation(a[old], b[new], z[old], zt[new])
        counts[extra] = v.shape[1]
        if v.shape[1]:
            e = (y - fitted)[old]
            # Do not let a different mean residual on updated dates act as an intercept.
            _, change = c._ridge(v, w, e, penalty)
            models[extra][new] += change - e.mean()

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        add(c.BASE, c.DELTA, x, xt)
        models[c.RAW] = models[c.BASE].copy()
        counts[c.RAW] = x.shape[1]+z.shape[1]
        if new.any() and old.any() and z.shape[1]:
            combined = c._ridge(np.column_stack((x, z)), np.column_stack((xt, zt)), y, penalty)[1]
            models[c.RAW][new] = combined[new]
        if quadratic:
            add(c.QUAD, c.QDELTA, *standard(c._quadratic(x), c._quadratic(xt), polynomial=True))
    if not all(np.isfinite(v).all() for v in models.values()):
        raise ArithmeticError("nonfinite prediction")
    return models, counts
