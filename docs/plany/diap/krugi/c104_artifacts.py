"""Immutable C104 artifacts/lifecycle and artifact-only verification.

No market loader, model, event generator, financial engine or rerun is
imported or invoked by verify(). All names/paths remain inside the run.
"""
import hashlib
import csv
import io
import json
import os
from pathlib import Path
import traceback
import uuid
import numpy as np
import pandas as pd


def serial(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(f'Unsupported JSON object {type(value).__name__}')


def canonical(value):
    return json.dumps(value, sort_keys=True, default=serial, separators=(',', ':'))


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def directory_sync(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_json(path, value, append=False):
    path = Path(path)
    with path.open('a' if append else 'x') as stream:
        stream.write(canonical(value)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory_sync(path.parent)


def safe_component(value):
    value = str(value)
    if not value or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for x in value):
        raise ValueError(f'Unsafe artifact component: {value}')
    return value


def save_table(frame, path, root):
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if Path(path).exists():
        raise FileExistsError(path)
    with Path(path).open('xb') as stream:
        frame.to_parquet(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    directory_sync(Path(path).parent)
    return dict(path=str(Path(path).relative_to(root)), sha256=file_sha(path),
        rows=len(frame), columns=list(frame.columns), dtypes=[str(x) for x in frame.dtypes])


class RunStore:
    def __init__(self, path, provenance, run_id=None):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=False)
        self.run_id = uuid.uuid4().hex if run_id is None else str(run_id)
        self.provenance_sha = hashlib.sha256(canonical(provenance).encode()).hexdigest()
        durable_json(self.root/'provenance.json', dict(run_id=self.run_id,
            provenance_sha256=self.provenance_sha, provenance=provenance))
        self.log('RUN_START', name='run')

    def log(self, status, **fields):
        record = dict(status=status, run_id=self.run_id,
                      provenance_sha256=self.provenance_sha, **fields)
        durable_json(self.root/'lifecycle.jsonl', record, append=True)
        return record

    def save_views(self, folder, result):
        views = {}
        for name, view in sorted(result['views'].items()):
            location = folder/safe_component(name)
            location.mkdir(exist_ok=False)
            records = {}
            for key, frame in sorted(view['tables'].items()):
                records[key] = save_table(frame, location/(safe_component(key)+'.parquet'), self.root)
            required = {'positions', 'events', 'trades', 'ledger', 'dni'}
            if not required.issubset(records):
                raise ValueError(f'Missing complete view tables: {required-set(records)}')
            views[name] = dict(artifacts=records, metadata=view.get('metadata', {}))
        return views

    def evaluate(self, name, strategy, callback, scorer=None, on_start=None):
        attempt = uuid.uuid4().hex
        folder = self.root/(safe_component(name)+'_'+attempt)
        folder.mkdir(exist_ok=False)
        start = self.log('START', name=name, strategy=strategy, attempt_id=attempt)
        durable_json(folder/'START.json', start)
        try:
            if on_start is not None:
                on_start(start)
            result = callback()
            views = self.save_views(folder, result)
            scores = {} if scorer is None else scorer(result)
            for view in views:
                views[view]['metrics'] = scores.get(view, {})
            manifest = dict(name=name, strategy=strategy, attempt_id=attempt,
                run_id=self.run_id, provenance_sha256=self.provenance_sha,
                views=views, metadata=result.get('metadata', {}))
            durable_json(folder/'manifest.json', manifest)
            self.log('SUCCESS', name=name, strategy=strategy, attempt_id=attempt,
                manifest=str((folder/'manifest.json').relative_to(self.root)),
                manifest_sha256=file_sha(folder/'manifest.json'))
            return manifest
        except BaseException as error:
            status = 'INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'ERROR'
            files = {str(p.relative_to(self.root)): file_sha(p)
                     for p in sorted(folder.rglob('*')) if p.is_file()}
            failure = self.log(status, name=name, strategy=strategy, attempt_id=attempt,
                exception=type(error).__name__, message=str(error), files=files,
                failure_manifest=str((folder/'failure.json').relative_to(self.root)),
                trace=traceback.format_exc())
            durable_json(folder/'failure.json', failure)
            raise

    def finish(self, result):
        prefix = (self.root/'lifecycle.jsonl').read_bytes()
        attempts = lifecycle_attempts([json.loads(x) for x in prefix.splitlines()])
        if any(value['terminal'] is None for value in attempts.values()):
            raise ValueError('Cannot finish with an unterminated attempt')
        durable_json(self.root/'result.json', result)
        inventory = tree_inventory(self.root)
        completion = dict(lifecycle_prefix_sha256=hashlib.sha256(prefix).hexdigest(),
            lifecycle_prefix_size=len(prefix), attempts=attempts, inventory=inventory)
        durable_json(self.root/'completion.json', completion)
        self.log('RUN_SUCCESS', name='run', result_sha256=file_sha(self.root/'result.json'),
                 completion_sha256=file_sha(self.root/'completion.json'))


def within(root, relative):
    path = (root/relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Artifact path escapes run directory')
    return path


def verify_table(root, record):
    path = within(root, record['path'])
    if file_sha(path) != record['sha256']:
        raise ValueError(f'Artifact digest mismatch: {path}')
    frame = pd.read_parquet(path)
    if len(frame) != record['rows'] or list(frame.columns) != record['columns']:
        raise ValueError(f'Artifact schema/row mismatch: {path}')
    if [str(x) for x in frame.dtypes] != record['dtypes']:
        raise ValueError(f'Artifact dtypes mismatch: {path}')
    return frame


def verify(path, require_complete=True):
    """Only reads the passed artifact tree; never calls a model/loader/RUN."""
    root = Path(path).resolve()
    record = json.loads((root/'provenance.json').read_text())
    actual = hashlib.sha256(canonical(record['provenance']).encode()).hexdigest()
    if actual != record['provenance_sha256']:
        raise ValueError('Provenance digest mismatch')
    target = record['provenance'].get('target_csv')
    if target is not None:
        verify_target(target)
    raw_log = (root/'lifecycle.jsonl').read_bytes()
    events = [json.loads(line) for line in raw_log.splitlines()]
    lifecycle_attempts(events)
    verify_completion(root, raw_log, events, require_complete)
    started, terminal, checked, money = set(), set(), 0, 0
    for event in events:
        if event['run_id'] != record['run_id'] or event['provenance_sha256'] != actual:
            raise ValueError('Lifecycle provenance/run mismatch')
        if event['status'] == 'START':
            started.add(event['attempt_id'])
        if event['status'] in ('SUCCESS', 'ERROR', 'INTERRUPTED'):
            terminal.add(event['attempt_id'])
        if event['status'] == 'SUCCESS':
            count, monetary = verify_success(root, event, actual,
                {} if target is None else target['values'])
            checked += count
            money += monetary
        for relative, expected in event.get('files', {}).items():
            if file_sha(within(root, relative)) != expected:
                raise ValueError('Failed-attempt artifact changed')
        if event['status'] in ('ERROR', 'INTERRUPTED'):
            failure = json.loads(within(root, event['failure_manifest']).read_text())
            if canonical(failure) != canonical(event):
                raise ValueError('Failure manifest differs from lifecycle')
        for item in event.get('artifacts', {}).values():
            if file_sha(within(root, item['path'])) != item['sha256']:
                raise ValueError('Archived source/metadata changed')
    if not terminal.issubset(started) or (require_complete and started != terminal):
        raise ValueError('Unfinished or unmatched attempt lifecycle')
    successes = [x for x in events if x['status'] == 'RUN_SUCCESS']
    if require_complete and len(successes) != 1:
        raise ValueError('No unique completed run')
    if successes and file_sha(root/'result.json') != successes[0]['result_sha256']:
        raise ValueError('Final result digest mismatch')
    status = 'PASS' if successes and started == terminal else 'INCOMPLETE'
    return dict(status=status, integrity='PASS', attempts=len(started), checked_tables=checked,
                saved_money_views=money,
                failed_attempts=sum(x['status'] in ('ERROR', 'INTERRUPTED') for x in events),
                run_id=record['run_id'], historical_reruns=0)


def tree_inventory(root):
    excluded = {'lifecycle.jsonl', 'completion.json'}
    return {str(p.relative_to(root)): file_sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and str(p.relative_to(root)) not in excluded}


def lifecycle_attempts(events):
    attempts = {}
    for event in events:
        if event['status'] == 'START':
            attempt = event['attempt_id']
            if attempt in attempts:
                raise ValueError('Duplicate attempt START')
            attempts[attempt] = dict(name=event['name'], strategy=event['strategy'], terminal=None)
        elif event['status'] in ('SUCCESS', 'ERROR', 'INTERRUPTED'):
            attempt = event['attempt_id']
            if attempt not in attempts or attempts[attempt]['terminal'] is not None:
                raise ValueError('Unmatched or duplicate terminal attempt')
            attempts[attempt]['terminal'] = event['status']
    return attempts


def verify_completion(root, raw_log, events, required):
    successes = [x for x in events if x['status'] == 'RUN_SUCCESS']
    if not successes and not required:
        return
    if len(successes) != 1:
        raise ValueError('No unique completed run')
    success = successes[0]
    path = root/'completion.json'
    if file_sha(path) != success['completion_sha256']:
        raise ValueError('Completion manifest changed')
    completion = json.loads(path.read_text())
    prefix_size = completion['lifecycle_prefix_size']
    prefix = raw_log[:prefix_size]
    if hashlib.sha256(prefix).hexdigest() != completion['lifecycle_prefix_sha256']:
        raise ValueError('Completed lifecycle prefix changed')
    if raw_log[prefix_size:] != (canonical(success)+'\n').encode():
        raise ValueError('Unexpected completed lifecycle suffix')
    attempts = lifecycle_attempts([json.loads(x) for x in prefix.splitlines()])
    if attempts != completion['attempts']:
        raise ValueError('Completed attempt inventory changed')
    if tree_inventory(root) != completion['inventory']:
        raise ValueError('Completed file inventory changed')


def verify_target(target):
    raw = bytes.fromhex(target['bytes_hex'])
    if hashlib.sha256(raw).hexdigest() != target['sha256']:
        raise ValueError('Target CSV byte digest mismatch')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    values = {}
    for row in rows:
        strategy, key = row['strategiya'], row['pokazatel']
        if key in values.setdefault(strategy, {}):
            raise ValueError('Duplicate target key')
        values[strategy][key] = float(row['znachenie'])
    if rows != target['rows'] or values != target['values']:
        raise ValueError('Target CSV stored values do not match exact bytes')


def verify_success(root, event, provenance_sha, target_values=None):
    from c104_saved_money import verify_view
    path = within(root, event['manifest'])
    if file_sha(path) != event['manifest_sha256']:
        raise ValueError('Manifest digest mismatch')
    manifest = json.loads(path.read_text())
    if manifest['provenance_sha256'] != provenance_sha or manifest['attempt_id'] != event['attempt_id']:
        raise ValueError('Manifest lifecycle mismatch')
    checked, money = 0, 0
    for view in manifest['views'].values():
        tables = {}
        for key, table in view['artifacts'].items():
            frame = verify_table(root, table)
            if key in {'positions', 'dni', 'trades', 'rate', 'best5_ranking',
                       'best5_selected', 'best5_reduced_days'}:
                tables[key] = frame
            checked += 1
        money += int(verify_view(tables, view.get('metrics', {}), manifest['strategy'],
                                {} if target_values is None else target_values))
    return checked, money
