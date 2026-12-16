"""Canonical portable Decimal40 beta; no float padding or platform precision."""
from decimal import Decimal
import numpy as np
from .ordinary839 import PRECISION


def encode(beta):
    beta = np.asarray(beta, dtype=object)
    if not all(isinstance(v, Decimal) and v.is_finite() for v in beta.flat):
        raise ValueError('finite Decimal beta required')
    strings = np.array([format(v, 'E') for v in beta.flat], dtype='U96').reshape(beta.shape)
    result = dict(beta_decimal=strings, beta_decimal_precision=np.array(PRECISION))
    np.testing.assert_array_equal(decode(result), beta)
    return result


def decode(payload):
    if int(payload['beta_decimal_precision']) != PRECISION:
        raise ValueError('wrong signed coefficient precision')
    strings = payload['beta_decimal']
    if strings.dtype.kind != 'U':
        raise ValueError('coefficient storage must be canonical unicode decimals')
    beta = np.array([Decimal(str(v)) for v in strings.flat], dtype=object).reshape(strings.shape)
    if not all(v.is_finite() and len(v.as_tuple().digits) <= PRECISION for v in beta.flat):
        raise ValueError('invalid exported coefficient')
    np.testing.assert_array_equal(np.array([format(v, 'E') for v in beta.flat], dtype='U96').reshape(beta.shape), strings)
    return beta
