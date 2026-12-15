"""Independent R22-S adapter; real IO only via explicit verified_load()."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
from datetime import date
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

HERE = Path(__file__).resolve().parent
G006 = HERE.parents[1]
PATH = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet')
FIELDS = ['ticker', 'date', 'rv']
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()


def project(dataset, end):
    predicate = ds.field('ticker').isin(NAMES)
    predicate &= ds.field('date') >= pa.scalar(pd.Timestamp('2014-01-01'))
    predicate &= ds.field('date') <= pa.scalar(pd.Timestamp(end))
    return dataset.to_table(columns=FIELDS, filter=predicate).to_pandas()


class PrefixSource:
    def __init__(self, frame, end, verify=True):
        self.end = pd.Timestamp(end)
        self.frame = frame.loc[frame.ticker.isin(NAMES) & frame.date.between('2014-01-01', self.end), FIELDS].copy()
        self.frame = self.frame.sort_values(['ticker', 'date'], kind='mergesort').reset_index(drop=True)
        self.receipts = []
        if verify:
            assert list(self.frame.columns) == FIELDS
            assert sorted(self.frame.ticker.unique()) == NAMES
            assert self.frame.ticker.map(lambda x: isinstance(x, str)).all()
            assert str(self.frame.date.dtype) == 'datetime64[ns]'
            assert self.frame.date.notna().all() and self.frame.date.eq(self.frame.date.dt.normalize()).all()
            assert str(self.frame.rv.dtype) == 'float64'
            assert np.isfinite(self.frame.rv.to_numpy()).all() and self.frame.rv.ge(0).all()
            assert not self.frame.duplicated(['ticker', 'date']).any()

    def values(self, day, query, stop):
        d, q, s = map(pd.Timestamp, [day, query, stop])
        assert d < q and d < s and d <= self.end
        # All three temporal conditions precede taking any RV value.
        prefix = self.frame.loc[self.frame.date.lt(q) & self.frame.date.lt(s), FIELDS]
        rows = prefix.loc[prefix.date.eq(d), ['ticker', 'rv']]
        self.receipts.append((d.isoformat(), q.isoformat(), s.isoformat(), len(rows)))
        return {ticker: float(rv) for ticker, rv in rows.itertuples(index=False, name=None)}

    def physical_prefix(self, query):
        prefix = self.frame.loc[self.frame.date.lt(pd.Timestamp(query)), FIELDS]
        return PrefixSource(prefix, self.end, verify=False)


def verified_load():
    # Must be called only after this adapter's synthetic gate and R22-S authorization.
    lock_path = G006 / 'reserve/R22_SOURCE_LOCK.json'
    expected_lock = '518fbae549c73df4a6f3bc8a6ac9b4274f1dfb330406542a639415938f9d14db'
    assert hashlib.sha256(lock_path.read_bytes()).hexdigest() == expected_lock
    lock = json.loads(lock_path.read_text())
    assert lock['path'] == str(PATH) and lock['fields'] == FIELDS
    with (G006 / 'checks/r22p/signatures.csv').open() as stream:
        own = list(csv.DictReader(stream))
    assert lock['rows'] == own
    spec = importlib.util.spec_from_file_location('independent_r22p_helpers', G006 / 'checks/r22p/audit.py')
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    frames, result = [], []
    for end in ['2016-12-31', '2018-12-31']:
        frame = helpers.ordered(project(ds.dataset(PATH, format='parquet'), end))
        helpers.expect_hash(frame, helpers.EXPECTED[end])
        frames.append(helpers.normalized(frame))
    helpers.nested(*frames)
    for end, frame in zip(['2016-12-31', '2018-12-31'], frames):
        for ticker in NAMES:
            group = frame.loc[frame.ticker.eq(ticker), FIELDS]
            result.append(dict(end=end, ticker=ticker, rows=str(len(group)), sha256=helpers.individual(group)))
    assert result == own
    return {'E2016': PrefixSource(frames[0], '2016-12-31'),
            'E2018': PrefixSource(frames[1], '2018-12-31')}, result
