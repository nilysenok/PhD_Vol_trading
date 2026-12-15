"""Fixed R22-P inputs; no imports of project loaders or author code."""
import csv
import datetime
import hashlib
import json
import platform
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

import core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
SOURCE = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet')
TABLES = ('docs/plany/gibrid/g006/parts/a558/sources.csv',
          'docs/plany/gibrid/g006/checks/a558/sources.csv')


def metadata():
    result = []
    for relative in TABLES:
        rows = {end: [] for end in core.ENDS}
        with (ROOT / relative).open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            core.require({'end', 'ticker', 'rv_sha'} <= set(reader.fieldnames), 'metadata header')
            for record in reader:
                raw = record['end']
                end = next((e for e in core.ENDS if raw in (e, e[:4])), None)
                if end is not None:
                    rows[end].append((record['ticker'], record['rv_sha']))
        for end, records in rows.items():
            core.require(len(records) == 17, 'metadata 17 rows ' + relative + ' ' + end)
            core.require(sorted(x[0] for x in records) == list(core.NAMES), 'metadata names')
            core.require(all(x[1] == core.EXPECTED[end] for x in records), 'metadata common SHA')
        result.append({'path': relative, 'early_rows': 34, 'common_SHA_confirmed': True})
    return result


def load(end):
    # Arrow applies both date bounds and names before materializing pandas.
    filters = [('date', '>=', datetime.datetime(2014, 1, 1)),
               ('date', '<=', datetime.datetime.fromisoformat(end)),
               ('ticker', 'in', list(core.NAMES))]
    table = pq.read_table(SOURCE, columns=core.FIELDS, filters=filters)
    return table.to_pandas()


def main():
    core.require(not (HERE / 'PROTOCOL.json').exists(), 'no overwrite protocol')
    core.require(not (HERE / 'SIGNATURES.csv').exists(), 'no overwrite signatures')
    frozen = json.loads((HERE / 'CODE_FREEZE.json').read_text())
    for name, digest in frozen['files'].items():
        core.require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest,
                     'code changed after freeze ' + name)
    report = {'stage': 'metadata', 'attempts': 0, 'evaluations': 0,
              'versions': {'python': platform.python_version(), 'pandas': pd.__version__,
                           'numpy': np.__version__, 'pyarrow': pyarrow.__version__},
              'source': str(SOURCE), 'columns': core.FIELDS}
    try:
        report['metadata'] = metadata()
        report['stage'] = 'limited_projection'
        frames = {end: load(end) for end in core.ENDS}
        report['stage'] = 'common_hashes_and_nesting'
        ordered = core.preflight(frames, core.EXPECTED.copy())
        report['common'] = core.EXPECTED.copy()
        report['normalized_common_equal'] = True
        report['exact_nesting'] = True
        # No individual hash is calculated until both full checks succeed.
        rows = core.individual(ordered)
        with (HERE / 'SIGNATURES.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['end', 'ticker', 'rows', 'sha256'],
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        report['rows'] = len(rows)
        report['signatures_sha256'] = hashlib.sha256((HERE / 'SIGNATURES.csv').read_bytes()).hexdigest()
        report['status'] = 'PASS_PRIMARY_EXTRACTION'
        report['stage'] = 'own_frozen'
    except Exception as error:
        report['status'] = 'STOP'
        report['error'] = str(error)
        with (HERE / 'INITIAL_STOP.txt').open('x') as stream:
            traceback.print_exc(file=stream)
        raise
    finally:
        with (HERE / 'PROTOCOL.json').open('x') as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
