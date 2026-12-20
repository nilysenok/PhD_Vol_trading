"""Look for elapsed and UTC markings inside seven selected receipt headers."""

import json
import os
import re

from capture import digest, encoded, verified
from clockwork import utc_now
from metadata import BASE, HERE

FIRST = '051e366c5e0c4c1db760f0e92057dc5e35ad45df7717cbdf96de6a84120c2292'
HEADERS = {f'S{k}_COUNT_01.json': 'publications' for k in (504, 505, 506, 604, 605)}
HEADERS.update({f'S6/study0{k}/pair01.jsonl': 'receipts' for k in (4, 5)})


def times(value, at='', level=0):
    if isinstance(value, list):
        for i, sub in enumerate(value):
            yield from times(sub, at + f'[{i}]', level + 1)
    if isinstance(value, dict):
        for name, sub in value.items():
            label = name if re.fullmatch('[a-zA-Z0-9_]{1,28}', name) else '*'
            path = at + '.' + label
            if label == 'role' and sub in ('author', 'independent'):
                yield path, sub
            if isinstance(sub, str) and re.fullmatch(r'2026-12-\d\d[T ]\d\d:\d\d:\d\d[.\dZ+:-]*', sub):
                yield path, sub
            if (type(sub) in (float, int) and
                    re.fullmatch('(?:elapsed|duration|wall|seconds|time)(?:_s|_seconds)?', label)):
                yield path, sub
            yield from times(sub, path, level + 1)


def schema(value):
    rows = [value] if not isinstance(value, list) else value
    return sorted({k for row in rows if isinstance(row, dict) for k in row
                   if re.fullmatch('[a-zA-Z0-9_]{1,28}', k)})


def receipt():
    raw = (HERE / 'capture01/events.jsonl').read_bytes()
    if digest(raw) != FIRST:
        raise ValueError('first capture mismatch')
    source = [r for r in map(json.loads, raw.splitlines()) if r.get('path') in HEADERS]
    if len(source) != len(HEADERS) or {r['path'] for r in source} != set(HEADERS):
        raise ValueError('unexpected selection')
    with (HERE / 'receipts01.jsonl').open('xb') as log:
        def emit(event, **details):
            log.write(encoded(dict(utc=utc_now(), event=event, calls=0, **details)))
            log.flush()
            os.fsync(log.fileno())

        emit('START', revision=BASE, pins=FIRST, code=digest((HERE / 'nested.py').read_bytes()),
             sources={r['path']: r['sha256'] for r in source})
        try:
            for spec in source:
                name = spec['path']
                raw = verified(spec['git_blob'])
                if digest(raw) != spec['sha256']:
                    raise ValueError('receipt mismatch')
                records = [raw] if name.endswith('.json') else raw.splitlines()
                for num, row in enumerate(map(json.loads, records), 1):
                    if HEADERS[name] in row:
                        value = row[HEADERS[name]]
                        emit('HEADER', path=name, line=num, fields=schema(value),
                             kind=type(value).__name__, marks=list(times(value)))
            emit('SUCCESS', count=len(source))
        except BaseException as exc:
            emit('STOP', error=type(exc).__name__)
            raise


if __name__ == '__main__':
    receipt()
