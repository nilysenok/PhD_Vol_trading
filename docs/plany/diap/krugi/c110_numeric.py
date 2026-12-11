"""Canonical integer/rational training arithmetic and fixed feature bins."""
import numbers
import numpy as np
from c110_spec import EDGES


def integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError('Expected lossless arbitrary integer, never float')
    return int(value)


def round_ratio(numerator, denominator):
    n, d = integer(numerator), integer(denominator)
    if d <= 0:
        raise ValueError('Positive exact denominator required')
    q, r = divmod(abs(n), d)
    if 2*r > d or (2*r == d and q % 2):
        q += 1
    return -q if n < 0 else q


def target_ticks(values):
    result = []
    for value in values:
        value = float(value)
        if not np.isfinite(value):
            raise ValueError('Nonfinite selected RETURN target')
        with np.errstate(over='ignore', invalid='ignore'):
            divided = np.float64(value)/np.float64(1e-8)
        if not np.isfinite(divided):
            raise ValueError('RETURN tick conversion overflow')
        result.append(int(round(float(divided))))
    return result


def bin_features(features):
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError('Defined features must be finite N,4')
    return np.column_stack([np.searchsorted(e, x[:, f], side='left')
                            for f, e in enumerate(EDGES)]).astype(np.uint8)


def validated_bins(features):
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[1] != 4 or x.dtype.kind not in 'iu':
        raise ValueError('Expected exact integer N,4 bins')
    if (x < 0).any() or (x > 7).any():
        raise ValueError('Feature bin outside 0..7')
    return x.astype(np.uint8, copy=False)
