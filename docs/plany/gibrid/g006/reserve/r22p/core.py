"""R22-P: three-field signatures only; no forecast or target code."""
import hashlib
import struct

import numpy as np
import pandas as pd

NAMES = tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
ENDS = ('2016-12-31', '2018-12-31')
EXPECTED = dict(zip(ENDS, (
    '48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b',
    '71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')))
FIELDS = ['ticker', 'date', 'rv']


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(frame, end):
    require(end in ENDS, 'unauthorized end')
    require(list(frame.columns) == FIELDS, 'projection columns')
    require(len(frame) > 0, 'empty projection')
    require(all(type(x) is str and x for x in frame.ticker), 'ticker strings')
    require(set(frame.ticker) == set(NAMES), '17 exact names')
    require(str(frame.date.dtype) == 'datetime64[ns]', 'date dtype')
    require(not frame.date.isna().any(), 'date NaT')
    require((frame.date == frame.date.dt.normalize()).all(), 'date time')
    require(frame.date.between('2014-01-01', end).all(), 'physical bounds')
    require(frame.rv.dtype == np.dtype('float64'), 'rv dtype')
    require(np.isfinite(frame.rv).all() and (frame.rv >= 0).all(), 'rv validity')
    require(not frame.duplicated(['ticker', 'date']).any(), 'duplicate')
    return frame.sort_values(['ticker', 'date'], kind='stable').reset_index(drop=True)


def aggregate(frame):
    values = pd.util.hash_pandas_object(frame[FIELDS], index=False)
    return hashlib.sha256(values.to_numpy(dtype='<u8').tobytes()).hexdigest()


def normalized(frame):
    out = frame.copy()
    out['ticker'] = out.ticker.astype(object)
    out['date'] = out.date.astype('datetime64[ns]')
    out['rv'] = out.rv.astype('float64')
    return out


def compare_bits(left, right):
    require(list(left.columns) == list(right.columns) == FIELDS, 'nested schema')
    require(len(left) == len(right), 'nested length')
    require(left.ticker.tolist() == right.ticker.tolist(), 'nested names')
    for field in ('date', 'rv'):
        require(left[field].to_numpy().tobytes() == right[field].to_numpy().tobytes(),
                'nested bits ' + field)


def preflight(frames, expected):
    require(expected == EXPECTED, 'expected SHA substitution')
    ordered = {}
    for end in ENDS:
        p = canonical(frames[end], end)
        require(aggregate(p) == expected[end], 'aggregate SHA ' + end)
        require(aggregate(normalized(p)) == expected[end], 'normalization SHA ' + end)
        ordered[end] = p
    restricted = ordered[ENDS[1]].loc[
        ordered[ENDS[1]].date <= ENDS[0], FIELDS].reset_index(drop=True)
    compare_bits(ordered[ENDS[0]], restricted)
    return ordered


def individual(ordered):
    rows = []
    for end in ENDS:
        for ticker in NAMES:
            p = ordered[end].loc[ordered[end].ticker == ticker]
            digest = hashlib.sha256()
            for name, date, rv in p.itertuples(index=False, name=None):
                digest.update(name.encode('utf-8'))
                digest.update(b'\0')
                digest.update(date.strftime('%Y-%m-%d').encode('ascii'))
                digest.update(b'\0')
                digest.update(struct.pack('<d', rv))
            rows.append(dict(end=end, ticker=ticker, rows=len(p), sha256=digest.hexdigest()))
    return rows
