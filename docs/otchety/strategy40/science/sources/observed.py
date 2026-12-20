"""Future diagnostics only. A missing update never changes any decision or prediction."""
from datetime import datetime, time
import numpy as np

if __package__:
    from . import conditional as c
else:
    import conditional as c


def _mask(rows, present):
    m = np.asarray(present)
    if m.dtype != np.dtype(bool) or m.shape != (len(rows),):
        raise ValueError("one boolean availability flag per opportunity")
    if np.any(c._features(rows, "z")[~m] != 0):
        raise ValueError("an absent update must carry only zeros")
    return m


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
    x, xt = c._standard(train_x, test_x)
    z, zt = c._standard(c._features(train, "z"), c._features(test, "z"))
    models, counts = {}, {}

    def add(base, extra, a, b):
        fitted, models[base] = c._ridge(a, b, y, penalty)
        counts[base], counts[extra] = a.shape[1], 0
        models[extra] = models[base].copy()
        if not (old.any() and new.any()):
            return
        # The projection and its standardisation have the SAME observed support.
        v, w = c._innovation(a[old], b[new], z[old], zt[new])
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
            add(c.QUAD, c.QDELTA, *c._standard(c._quadratic(x), c._quadratic(xt)))
    if not all(np.isfinite(v).all() for v in models.values()):
        raise ArithmeticError("nonfinite prediction")
    return models, counts
