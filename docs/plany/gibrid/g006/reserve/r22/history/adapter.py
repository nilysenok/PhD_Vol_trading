"""Own R22-S adapter: three fields, two literal early bounds, no E."""
import csv
import hashlib
import json
from datetime import date, datetime, timedelta
from pathlib import Path
import struct
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
BASE, RESERVE = HERE.parent, HERE.parent.parent
NAMES = tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
FIELDS = ['ticker', 'date', 'rv']
ENDS = {'E2016': '2016-12-31', 'E2018': '2018-12-31'}
COMMON = {'2016-12-31': '48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b',
          '2018-12-31': '71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc'}
SOURCE = '/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
AUTH_SHA = '33f35c2fc3d73f3f929613d3f0181cd7f482605ee95de68b7ad46d5f24b2ed3e'
SOURCE_LOCK_SHA = '518fbae549c73df4a6f3bc8a6ac9b4274f1dfb330406542a639415938f9d14db'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(frame, end):
    require(end in COMMON, 'unauthorized end')
    require(list(frame.columns) == FIELDS and len(frame) > 0, 'three-field projection')
    require(all(type(v) is str for v in frame.ticker), 'UTF-8 names')
    require(set(frame.ticker) == set(NAMES), '17 exact names')
    require(str(frame.date.dtype) == 'datetime64[ns]', 'date ns/no timezone')
    require(not frame.date.isna().any(), 'date NaT')
    require((frame.date == frame.date.dt.normalize()).all(), 'date midnight')
    require(frame.date.between('2014-01-01', end).all(), 'physical prefix')
    require(frame.rv.dtype == np.dtype('float64'), 'original binary64 RV')
    require(np.isfinite(frame.rv).all() and (frame.rv >= 0).all(), 'finite nonnegative RV')
    require(not frame.duplicated(['ticker', 'date']).any(), 'duplicate source key')
    return frame.sort_values(['ticker', 'date'], kind='stable').reset_index(drop=True)


def common(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame[FIELDS], index=False)
                          .to_numpy(dtype='<u8').tobytes()).hexdigest()


def signatures(frame, end):
    rows = []
    for ticker in NAMES:
        subset = frame.loc[frame.ticker == ticker]
        h = hashlib.sha256()
        for name, day, value in subset.itertuples(index=False, name=None):
            h.update(name.encode('utf-8')+b'\0'+day.strftime('%Y-%m-%d').encode('ascii')+b'\0')
            h.update(struct.pack('<d', value))
        rows.append(dict(end=end, ticker=ticker, rows=str(len(subset)), sha256=h.hexdigest()))
    return rows


def production_lock():
    require(hashlib.sha256((RESERVE/'R22_S.md').read_bytes()).hexdigest() == AUTH_SHA,
            'historical S authorization changed')
    payload = (RESERVE/'R22_SOURCE_LOCK.json').read_bytes()
    require(hashlib.sha256(payload).hexdigest() == SOURCE_LOCK_SHA, 'source lock SHA')
    lock = json.loads(payload)
    require(lock['path'] == SOURCE and lock['fields'] == FIELDS, 'literal source projection')
    with (RESERVE/'r22p/SIGNATURES.csv').open() as stream:
        own = list(csv.DictReader(stream))
    require(own == lock['rows'], 'own P signatures disagree')
    require(hashlib.sha256((RESERVE/'r22p/SIGNATURES.csv').read_bytes()).hexdigest()
            == lock['sha256_csv'], 'own P bytes SHA')
    return lock


class PrefixSource:
    names = NAMES
    kind = 'R22_APPROVED_PREFIX_SOURCE'

    def __init__(self, frame, end, mode, evidence):
        self._frame = canonical(frame, end)
        self.end, self.mode, self.evidence = date.fromisoformat(end), mode, evidence
        self.calls = []
        self.recipe = 'R22-S three-field strict morning prefix; '+mode+'; end='+end

    def receive(self, day, asof):
        require(date(2014, 1, 1) <= day <= self.end, 'source day outside admitted bound')
        require(day < asof <= self.end+timedelta(days=1), 'source day/asof clock')
        # Restrict the admitted frame before materializing any replay RV vector.
        ceiling = min(asof-timedelta(days=1), self.end)
        past = self._frame.loc[self._frame.date <= pd.Timestamp(ceiling), FIELDS]
        current = past.loc[past.date == pd.Timestamp(day), FIELDS].sort_values('ticker')
        self.calls.append(day)
        return [(name, float(value)) for name, _, value in current.itertuples(index=False, name=None)]


def load_history(branch, on_open=None):
    require(branch in ENDS, 'unauthorized branch')
    lock = production_lock()
    end = ENDS[branch]
    filters = [('date', '>=', datetime(2014, 1, 1)),
               ('date', '<=', datetime.fromisoformat(end)), ('ticker', 'in', list(NAMES))]
    if on_open is not None:
        on_open(dict(branch=branch, end=end, fields=FIELDS, path=SOURCE))
    frame = canonical(pq.read_table(SOURCE, columns=FIELDS, filters=filters).to_pandas(), end)
    require(common(frame) == COMMON[end], 'aggregate SHA')
    normalized = frame.astype({'ticker': object, 'date': 'datetime64[ns]', 'rv': 'float64'})
    require(common(normalized) == COMMON[end], 'normalized aggregate SHA')
    expected = [r for r in lock['rows'] if r['end'] == end]
    require(signatures(frame, end) == expected, '17 individual signatures')
    if branch == 'E2018':
        short = frame.loc[frame.date <= '2016-12-31', FIELDS].reset_index(drop=True)
        require(common(short) == COMMON['2016-12-31'], 'nested aggregate SHA')
        require(signatures(short, '2016-12-31') == [r for r in lock['rows'] if r['end'] == '2016-12-31'],
                'nested individual signatures')
    evidence = dict(branch=branch, end=end, common_sha256=COMMON[end],
                    individual_signatures_match=True, normalized_match=True,
                    S_authorization_sha256=AUTH_SHA, full_file_sha_calculated=False)
    return PrefixSource(frame, end, 'history', evidence)


def fixture_source(frame, end):
    p = canonical(frame, end)
    return PrefixSource(p, end, 'fixture', dict(common_sha256=common(p),
                        individual=signatures(p, end), artificial_only=True))
