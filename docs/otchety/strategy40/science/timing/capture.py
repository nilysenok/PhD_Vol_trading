"""One fixed Git snapshot, no worktree inputs, signal values or trading imports."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path

from clockwork import utc_now
from metadata import BASE, HERE, ROOT, SOURCES_SHA, git, markers


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def manifest():
    raw = (HERE / 'sources.tsv').read_bytes()
    if digest(raw) != SOURCES_SHA:
        raise ValueError('input list changed')
    specs = list(csv.DictReader(io.StringIO(raw.decode()), delimiter='\t'))
    tree = git('ls-tree', '-r', BASE + ':' + ROOT).decode()
    names = {path: mode.split()[2] for line in tree.splitlines()
             for mode, path in [line.split('\t', 1)] if mode.startswith('100644 blob ')}
    if (len(specs) != 107 or len(set(r['path'] for r in specs)) != len(specs) or
            any(names.get(r['path']) != r['git_blob'] for r in specs)):
        raise ValueError('not the approved Git tree')
    return specs


def verified(oid):
    payload = git('cat-file', 'blob', oid)
    prefix = f'blob {len(payload)}\0'.encode()
    if hashlib.sha1(prefix + payload).hexdigest() != oid:
        raise ValueError('blob mismatch')
    return payload


def project(row):
    """Output only technical metadata. Never follow references in the inputs."""
    projected = {}
    for key, value in row.items():
        if isinstance(value, str):
            if re.fullmatch(r'2026-12-\d\d[T ]\d\d:\d\d:\d\d[.\dZ+:-]*', value):
                projected[key] = value
            elif (key in {'event', 'phase', 'kind', 'step', 'action', 'stage', 'status',
                          'state', 'type', 'role', 'task', 'run', 'run_id', 'attempt', 'id'}
                  and re.fullmatch(r'[a-zA-Z0-9_:.\-]{1,24}', value)):
                projected[key] = value
        elif (type(value) in (float, int) and
              key in {'elapsed', 'elapsed_s', 'seconds', 'duration', 'duration_s',
                      'elapsed_seconds', 'round', 'attempt'}):
            projected[key] = value
    return projected


def records(path, raw):
    stream = [raw] if path.endswith('.json') else raw.splitlines()
    rows = (json.loads(line) for line in stream)
    projected, fields = [], set()
    for i, row in enumerate(rows, 1):
        fields.update(row.keys())
        meta = project(row)
        if meta:
            projected.append([i, meta])
        if path.endswith('_COUNT_01.json'):
            for key, val in row.items():
                if isinstance(val, dict):
                    fields.update(key + '.' + v for v in val.keys())
                    if project(val):
                        projected.append([i, {key: project(val)}])
    return dict(path=path, fields=sorted(fields), size=len(stream), marks=projected)


def encoded(row):
    return (json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode()


def capture(out, allow):
    if allow != SOURCES_SHA or not re.fullmatch(r'[0-9]{2}', out):
        raise ValueError('expected attempt and approved SHA-256')
    folder = HERE / ('capture' + out)
    folder.mkdir()
    with (folder / 'events.jsonl').open('xb') as log:
        def emit(event, **details):
            log.write(encoded(dict(utc=utc_now(), event=event, calls=0, **details)))
            log.flush()
            os.fsync(log.fileno())

        files = ['capture.py', 'clockwork.py', 'metadata.py']
        emit('START', revision=BASE, sources_sha256=allow,
             code={f: digest((HERE / f).read_bytes()) for f in files})
        try:
            specs = manifest()
            with (folder / 'times.jsonl').open('xb') as times:
                for spec in specs:
                    raw = verified(spec['git_blob'])
                    emit('PIN', sha256=digest(raw), **spec)
                    times.write(encoded(records(spec['path'], raw)))
            data = (folder / 'times.jsonl').read_bytes()
            git_marks = b''.join(map(encoded, markers()))
            (folder / 'commits.jsonl').write_bytes(git_marks)
            emit('SUCCESS', times=digest(data), commits=digest(git_marks), count=len(specs))
        except BaseException as exc:
            emit('STOP', error=type(exc).__name__)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt')
    parser.add_argument('approved_sha256')
    args = parser.parse_args()
    capture(args.attempt, args.approved_sha256)
