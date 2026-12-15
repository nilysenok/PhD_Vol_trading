"""Independent R22-P, no forecasts, no author implementation."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import struct
import sys
import traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT.parents[3]
SOURCE = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet')
FIELDS = ['ticker', 'date', 'rv']
NAMES = sorted('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
ENDS = ['2016-12-31', '2018-12-31']
EXPECTED = dict(zip(ENDS, ['48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b', '71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc']))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, obj):
    with (OUT / name).open('x') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def ordered(frame):
    assert list(frame.columns) == FIELDS, 'projection fields/order'
    assert frame.ticker.map(lambda x: isinstance(x, str)).all(), 'ticker UTF-8 strings'
    for value in frame.ticker.unique():
        value.encode('utf-8', errors='strict')
    assert str(frame.date.dtype) == 'datetime64[ns]', 'date dtype'
    assert frame.date.notna().all(), 'empty date'
    assert frame.date.eq(frame.date.dt.normalize()).all(), 'intraday date'
    assert str(frame.rv.dtype) == 'float64', 'rv dtype'
    assert np.isfinite(frame.rv.to_numpy()).all(), 'nonfinite rv'
    assert frame.rv.ge(0).all(), 'negative rv'
    assert not frame.duplicated(['ticker', 'date']).any(), 'duplicate key'
    return frame.sort_values(['ticker', 'date'], kind='mergesort').reset_index(drop=True)


def select(frame, end):
    mask = frame.ticker.isin(NAMES) & frame.date.between('2014-01-01', end)
    return ordered(frame.loc[mask, FIELDS])


def normalized(frame):
    out = frame.copy()
    out['ticker'] = out.ticker.astype(str).astype(object)
    out['date'] = out.date.astype('datetime64[ns]')
    out['rv'] = out.rv.astype('float64')
    return ordered(out)


def aggregate(frame):
    words = pd.util.hash_pandas_object(frame[FIELDS], index=False).to_numpy()
    return hashlib.sha256(np.asarray(words, dtype='<u8').tobytes(order='C')).hexdigest()


def expect_hash(frame, expected):
    assert aggregate(frame) == expected, 'aggregate SHA mismatch'
    assert aggregate(normalized(frame)) == expected, 'normalized aggregate mismatch'


def nested(short, long):
    cut = long.loc[long.date.le(pd.Timestamp(ENDS[0])), FIELDS].reset_index(drop=True)
    pd.testing.assert_frame_equal(short, cut, check_exact=True)
    assert np.array_equal(short.rv.to_numpy().view(np.uint64), cut.rv.to_numpy().view(np.uint64)), 'bitwise nesting'


def individual(frame):
    digest = hashlib.sha256()
    for ticker, date, rv in frame[FIELDS].itertuples(index=False, name=None):
        digest.update(ticker.encode('utf-8'))
        digest.update(b'\x00')
        digest.update(date.strftime('%Y-%m-%d').encode('ascii'))
        digest.update(b'\x00')
        digest.update(struct.pack('<d', rv))
    return digest.hexdigest()


def documentary():
    result = {}
    for rel in ['parts/a558/sources.csv', 'checks/a558/sources.csv']:
        path = ROOT / rel
        with path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r['end'] in ENDS]
        for end in ENDS:
            group = [r for r in rows if r['end'] == end]
            assert len(group) == 17, 'old metadata cardinality'
            assert sorted(r['ticker'] for r in group) == NAMES, 'old metadata names'
            assert {r['rv_sha'] for r in group} == {EXPECTED[end]}, 'old aggregate mismatch'
        result[rel] = {'early_rows': len(rows), 'rv_sha': EXPECTED}
    return result


def historical():
    seal = json.loads((OUT / 'PREFREEZE.json').read_text())
    assert seal['files']['audit.py'] == sha(OUT / 'audit.py'), 'frozen code changed'
    assert seal['files']['test_audit.py'] == sha(OUT / 'test_audit.py'), 'frozen tests changed'
    assert seal['synthetic_pass'], 'synthetic gate'
    docs = documentary()
    frames = []
    for end in ENDS:
        predicate = ds.field('ticker').isin(NAMES)
        predicate = predicate & (ds.field('date') >= pa.scalar(pd.Timestamp('2014-01-01')))
        predicate = predicate & (ds.field('date') <= pa.scalar(pd.Timestamp(end)))
        table = ds.dataset(SOURCE, format='parquet').to_table(columns=FIELDS, filter=predicate)
        frame = ordered(table.to_pandas())
        assert sorted(frame.ticker.unique()) == NAMES, 'historical names'
        assert frame.date.between('2014-01-01', end).all(), 'filter boundary'
        expect_hash(frame, EXPECTED[end])
        frames.append(normalized(frame))
    nested(*frames)
    rows = []
    for end, frame in zip(ENDS, frames):
        for ticker in NAMES:
            group = frame.loc[frame.ticker.eq(ticker), FIELDS]
            rows.append({'end': end, 'ticker': ticker, 'rows': len(group), 'sha256': individual(group)})
    assert len(rows) == 34
    with (OUT / 'signatures.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['end', 'ticker', 'rows', 'sha256'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    dump('CHECK.json', {'status': 'PASS_OWN_SEALED', 'source': str(SOURCE), 'fields': FIELDS,
                       'ends': ENDS, 'old_metadata': docs, 'aggregate': EXPECTED,
                       'normalization': 'ticker object from str; date datetime64[ns]; rv float64',
                       'nesting': 'exact including rv bits', 'signatures': 34,
                       'versions': {'python': platform.python_version(), 'pandas': pd.__version__,
                                    'numpy': np.__version__, 'pyarrow': pa.__version__}})
    dump('FROZEN_OWN.json', {'status': 'SEALED_BEFORE_AUTHOR_READ',
                           'files': {n: sha(OUT / n) for n in ['audit.py', 'test_audit.py', 'PREFREEZE.json', 'signatures.csv', 'CHECK.json']}})
    print('PASS: both aggregate hashes, exact nesting; 34 individual signatures sealed.')


if __name__ == '__main__':
    try:
        assert sys.argv[1:] == ['--historical-projection-only']
        historical()
    except BaseException:
        with (OUT / 'STOP_INITIAL.txt').open('x') as stream:
            traceback.print_exc(file=stream)
        raise
