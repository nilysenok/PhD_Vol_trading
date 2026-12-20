"""Small synthetic REF wave. No historical run mode or mutable global registry."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys

import numpy as np
import pandas as pd

from r05_adapter import (DIAP, FINANCE, HERE, PAPERS, PROJECT, SOURCE, TRADE, assemble,
                         bind, fingerprints, require)
from r05_synthetic import fixture, check_fixture

TEMP = PROJECT / 'data/run/strategy40/S5'
ROLES = ('author', 'independent')
CASES = ('positive', 'cash')
CASE_ID = 'C118:S5-1'
BUDGET = 128 * 1024**2
EPS = 2.e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bindings():
    bind()
    from c104_provenance import source_closure
    from c110_provenance import environment
    docs = (SOURCE / 'c103_unit_actions.json', SOURCE / 'c105_rate_actions.json',
            SOURCE / 'key_rate_2014_2017_primary.csv', SOURCE.parent / 'kartochki/C105_RATE_VIEW.md',
            SOURCE.parent / 'celi_chestnyj.csv')
    local = [Path(__file__).resolve(), HERE / 'r05_synthetic.py', HERE / 'r05_adapter.py']
    code = source_closure(local, folders=[HERE, SOURCE, FINANCE])
    pins = dict(re.findall(r'^\| (\w+\.py) \| ([a-f0-9]{64}) \|$', (HERE / 'REF_PROTOCOL.md').read_text(), re.M))
    require(len(pins) == 10 and all(sha(SOURCE / name) == pin for name, pin in pins.items()),
            'method pins')
    files = set(code) | set(docs) | {HERE / 'REF_PROTOCOL.md'}
    return dict(environment=environment(), files={
        str(path.relative_to(PROJECT.parent)): sha(path) for path in sorted(files)})


def location(name):
    require(bool(re.fullmatch(r'ref05_[a-zA-Z0-9_-]+', name)), 'invalid run ID')
    require(TEMP.resolve() == TEMP, 'no alternate root')
    return TEMP / name


def emit(path, status, **fields):
    from c104_artifacts import durable_json
    durable_json(path, dict(status=status, time=datetime.now(timezone.utc).isoformat(),
                            **fields), append=True)


def persist(folder, key, frame):
    from c104_artifacts import directory_sync
    target = folder / (key + '.parquet')
    raw = frame.to_parquet(index=False)
    used = sum(p.stat().st_size for p in folder.parent.rglob('*') if p.is_file())
    require(used + len(raw) + 2**20 < BUDGET, 'role budget')
    require(shutil.disk_usage(folder).free >= 3 * BUDGET + len(raw), 'disk reserve')
    with target.open('xb') as f:
        require(f.write(raw) == len(raw), 'short write')
        f.flush()
        os.fsync(f.fileno())
    directory_sync(folder)
    require(sha(target) == hashlib.sha256(raw).hexdigest(), 'write mismatch')
    return dict(path=target.name, sha256=sha(target), rows=len(frame),
                columns=list(frame.columns), dtypes=list(map(str, frame.dtypes)))


def execute(root, role, case):
    from c104_artifacts import durable_json
    from c106_spec import GOALS
    folder = root / role / case
    folder.mkdir(parents=True, exist_ok=False)
    log = folder / 'run.jsonl'
    emit(log, 'START', role=role, case=case, policy=CASE_ID, mode='SYNTHETIC')
    try:
        if role == 'author':
            import c118_pipeline as impl
        else:
            import c118_independent_pipeline as impl
        selected = fixture(case)
        views = assemble(selected)
        check_fixture(selected, views)
        provenance = dict(fingerprints(views), target_csv=dict(values=GOALS), synthetic=True)
        durable_json(folder / 'input.json', provenance)
        emit(log, 'INPUT', sha256=sha(folder / 'input.json'))
        result = impl.central_result(views[0], CASE_ID, years=range(2015, 2022), offset=0)
        view = result['views']['primary']
        records = {k: persist(folder, k, v) for k, v in sorted(view['tables'].items())}
        metrics = impl.score_result(result, 'S5')['primary']
        require(fingerprints(views)['full_market'] == provenance['full_market'], 'input mutated')
        manifest = dict(name=CASE_ID, strategy='S5', role=role, case=case,
                        artifacts=records, metrics=metrics, metadata=view['metadata'])
        durable_json(folder / 'manifest.json', manifest)
        require(sum(p.stat().st_size for p in folder.parent.rglob('*') if p.is_file())
                < BUDGET - 65536, 'metadata budget')
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR', reason=repr(exc))
        raise
    emit(log, 'SUCCESS', sha256=sha(folder / 'manifest.json'))


def saved(root, role, case):
    from c104_artifacts import verify_table
    from c105_rates import load_actions
    from c118_saved import verify_view
    folder = root / role / case
    rows = list(map(json.loads, (folder / 'run.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows] == ['START', 'INPUT', 'SUCCESS'], 'lifecycle')
    require(rows[0]['role'] == role and rows[0]['case'] == case
            and rows[0]['policy'] == CASE_ID and rows[0]['mode'] == 'SYNTHETIC', 'start binding')
    require(rows[1]['sha256'] == sha(folder / 'input.json')
            and rows[2]['sha256'] == sha(folder / 'manifest.json'), 'manifest pin')
    provenance = json.loads((folder / 'input.json').read_text())
    manifest = json.loads((folder / 'manifest.json').read_text())
    require(manifest['role'] == role and manifest['case'] == case
            and manifest['name'] == CASE_ID and manifest['strategy'] == 'S5', 'identity')
    records = manifest['artifacts']
    require(all(r['path'] == key + '.parquet' and key.isidentifier() for key, r in records.items())
            and all(p.is_file() and not p.is_symlink() for p in folder.iterdir())
            and {p.name for p in folder.iterdir()} == {r['path'] for r in records.values()}
            | {'run.jsonl', 'manifest.json', 'input.json'}, 'inventory')
    verify_view(folder, provenance, manifest, 'primary', manifest, load_actions())
    tables = {k: verify_table(folder, v) for k, v in records.items()}
    return tables, manifest['metrics'], provenance


def oracle(tables, case):
    n = 119 if case == 'positive' else 0
    pos = tables['positions']
    require(len(pos) == 10812 and set(pos.ticker) == set(PAPERS)
            and not pos.loc[pos.vremya < TRADE, 'position'].any(), 'warmup/nonempty positions')
    trades = tables['trades']
    require(len(trades) == n and len(tables['ledger']) == 2*n
            and len(tables['orders']) == len(tables['events']) == n, 'known order counts')
    if n:
        require(set(trades.vhod.dt.strftime('%H:%M')) == {'18:20'}
                and set(trades.vyhod.dt.strftime('%H:%M')) == {'10:30'}
                and (trades.cena_vhoda == 150.).all() and (trades.cena_vyhoda == 100.).all(),
                'known fill')
        np.testing.assert_allclose(trades.rezultat, math.log(100/150)-.001, atol=EPS, rtol=0.)
    require(len(tables['best5_selected']) == (6 if n else 0), 'W5 count')
    fees = math.fsum(tables['dni'].komissiya)
    total = math.fsum(tables['dni'].net)
    require(abs(fees - .001*n) < EPS and abs(total - n*(math.log(100/150)-.001)) < EPS,
            'known net and commission')
    return dict(events=n, buys=n, sells=n, removed=len(tables['best5_selected']),
                aggregate_net=total, aggregate_fees=fees)


def parity(a, b):
    from c118_compare import numeric, compare_frame
    from c110_saved_source import NATIVE
    left, first, inputs = a
    right, second, check = b
    require(inputs == check and set(left) == set(right), 'role input or inventory mismatch')
    numeric(first, second, 'REF')
    keys = {'trades': ['ticker', 'vhod'], 'best5_selected': ['rank'], 'best5_ranking': ['rank'],
            'positions': ['ticker', 'bar'], 'source_native': ['ticker', 'bar'],
            'crossings': ['ticker', 'bar', 'direction'], 'evening': ['ticker', 'day'],
            'source_common': ['ticker', 'den'], 'dni': ['ticker', 'den'],
            'best5_reduced_days': ['ticker', 'den']}
    maximum = 0.
    for name in sorted(left):
        x, y = left[name], right[name]
        order = keys.get(name, ['date'] if 'date' in x else ['ticker', 'bar'])
        cols = list(x)
        if name == 'source_native':
            cols = ['ticker', *NATIVE]
        elif name == 'source_common':
            cols = 'ticker den A20 Q0 A20_defined Q0_defined'.split()
        compare_frame(x, y, cols, name, order)
        for col in cols:
            if x[col].dtype.kind != 'f' or name in ('crossings', 'events', 'ledger', 'positions',
                                                     'rate', 'orders', 'decisions') or col.startswith('cena_'):
                pd.testing.assert_series_equal(x[col].reset_index(drop=True), y[col].reset_index(drop=True),
                                               check_dtype=False, check_exact=True, obj=name + '.' + col)
            elif len(x):
                delta = np.abs(x[col].to_numpy(float) - y[col].to_numpy(float))
                maximum = max(maximum, np.max(delta[np.isfinite(delta)], initial=0.))
    return dict(tables=len(left), rows=sum(map(len, left.values())), max_abs_table_delta=maximum)


def audit(root):
    results = {}
    for case in CASES:
        left, right = (saved(root, role, case) for role in ROLES)
        totals = oracle(left[0], case)
        oracle(right[0], case)
        results[case] = dict(totals, **parity(left, right))
    return results


def receipts(root):
    return {str(p.relative_to(root)): sha(p) for role in ROLES
            for p in sorted((root / role).rglob('*')) if p.is_file()}


def run(name):
    root = location(name)
    refs = bindings()
    require(shutil.disk_usage(PROJECT).free > 4 * BUDGET, 'wave reserve')
    root.mkdir(exist_ok=False, parents=True)
    log = root / 'wave.jsonl'
    emit(log, 'START', name=name, mode='SYNTHETIC', sources=refs)
    try:
        for role in ROLES:
            for case in CASES:
                execute(root, role, case)
        result = audit(root)
        require(bindings() == refs, 'code or environment changed')
        files = receipts(root)
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',
             reason=repr(exc), saved=receipts(root))
        raise
    emit(log, 'SUCCESS', result=result, saved=files)
    return result


def verify(name):
    root = location(name)
    require(root.resolve() == root, 'unexpected root')
    rows = list(map(json.loads, (root / 'wave.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows] == ['START', 'SUCCESS']
            and rows[0]['mode'] == 'SYNTHETIC' and rows[0]['name'] == name, 'incomplete wave')
    require(rows[0]['sources'] == bindings() and rows[1]['saved'] == receipts(root), 'changed evidence')
    result = audit(root)
    require(result == rows[1]['result'], 'verification changed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify'))
    parser.add_argument('name')
    args = parser.parse_args()
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP / 'numba')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    print(json.dumps((run if args.action == 'run' else verify)(args.name), sort_keys=True))
