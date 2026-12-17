# -*- coding: utf-8 -*-
"""Metadata projections only; never import project readers or decode numerical payload."""
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
ALLOWED = {'ticker', 'stock', 'date', 'tp', 'step', 'rol', 'h', 'horizon', 'versiya'}


def paths():
    root = BASE.parent
    for h in (1, 5, 22):
        for branch in ('full', 'T2019'):
            suffix = '' if branch == 'full' else '_T2019'
            yield ('harj', branch, h, root / 'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady' / ('HARJ_K14.L6250.J5-6-8-10-12.W62.U125' + suffix + '_h%d.parquet' % h))
            for ver, prefix in (('x026', 'XGB_X026'), ('x032', 'XGB_BAZA')):
                yield ('xgb_' + ver, branch, h, root / ('PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_' + ver) / (prefix + suffix + '_h%d.parquet' % h))
            for key in (('h22', 'h22k1') if h == 22 else ('h%d' % h,)):
                yield ('lgbm_' + key, branch, h, root / 'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady' / ('LGBM_NH_' + branch + '_' + key + '.parquet'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inspect():
    out = []
    for component, branch, h, path in paths():
        row = dict(component=component, branch=branch, h=h, path=str(path), exists=path.exists())
        if not path.exists():
            out.append(row)
            continue
        schema, footer = pq.read_schema(path), pq.read_metadata(path)
        cols = [name for name in schema.names if name in ALLOWED]
        if 'date' not in cols or not ({'ticker', 'stock'} & set(cols)):
            raise RuntimeError('No approved metadata axes: ' + str(path))
        # Predicate pushdown and approved columns only. No f/rv/anchor values.
        start, end = ('2019-01-01', '2020-01-01') if branch == 'T2019' else ('2017-01-01', '2026-01-01')
        import datetime
        filters = [('date', '>=', datetime.datetime.fromisoformat(start)), ('date', '<', datetime.datetime.fromisoformat(end))]
        table = pq.read_table(path, columns=cols, filters=filters)
        values = table.to_pydict()
        row.update(sha256=sha(path), bytes=path.stat().st_size, schema={field.name: str(field.type) for field in schema}, footer_rows=footer.num_rows, row_groups=footer.num_row_groups, projected_columns=cols, projected_rows=table.num_rows)
        for key in cols:
            known = [str(x) for x in values[key] if x is not None]
            row[key] = dict(nulls=len(values[key]) - len(known), minimum=min(known) if known else None, maximum=max(known) if known else None)
            if key not in ('date', 'tp'):
                row[key]['unique'] = sorted(set(known))
        ticker = 'ticker' if 'ticker' in values else 'stock'
        keys = list(zip(values[ticker], values['date']))
        row['duplicate_ticker_origin'] = len(keys) - len(set(keys))
        row['metadata_target_key_sha256'] = hashlib.sha256('\n'.join(sorted('|'.join(map(str, k)) for k in zip(values[ticker], values['date'], values['tp']))).encode()).hexdigest()
        row['metadata_key_sha256'] = hashlib.sha256('\n'.join(sorted('|'.join(map(str, k)) for k in keys)).encode()).hexdigest()
        out.append(row)
    if len(out) != 26 or not all(item['exists'] for item in out):
        raise RuntimeError('Canonical metadata delivery incomplete')
    return dict(scope='METADATA_ONLY_NOT_ADMISSION', numerical_payload_columns_read=[], forecast_target_metrics_read=False, files=out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = inspect()
    target = HERE / 'metadata_v2.json'
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.check:
        if target.read_text() != text:
            raise SystemExit('METADATA CHECK FAIL')
        print('PASS: metadata-only deterministic replay, %d files' % len(result['files']))
    else:
        if target.exists():
            raise SystemExit('Refuse overwrite')
        target.write_text(text)
        print('PASS: metadata-only manifest, %d files' % len(result['files']))
