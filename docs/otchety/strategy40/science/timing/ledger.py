"""Reconstruct intervals only from the fixed, filtered time headers."""

import re
from collections import Counter
from pathlib import Path

from clockwork import micros, partition, sec, union
from windows import bounds

SIX = {'rotation': '04', 'conflict': '05', 'morning': '06'}
PHASES = ('calc', 'verify', 'paired', 'prep', 'audit', 'publication', 'docs', 'wait')


def stamp(row):
    return row.get('utc') or row.get('time')


def status(row):
    return row.get('event') or row.get('status') or row.get('state')


def entry(header, key, job, phase, left, right, internal=''):
    lo, a = left
    hi, b = right
    start, end = stamp(a), stamp(b)
    if bool(start) != bool(end):
        raise ValueError('incomplete timing')
    wall = ''
    if start:
        elapsed = micros(end) - micros(start)
        if elapsed < 0:
            raise ValueError('negative interval')
        wall = sec(elapsed)
    return dict(key=key, job=job, phase=phase, source=header['path'], first=lo, last=hi,
                status=status(b), start_utc=start or '', end_utc=end or '',
                wall_s=wall, internal_s=internal)


def s2(header):
    seen = set()
    ok = Counter()
    marks = header['marks']
    for i in range(0, len(marks), 2):
        a, b = marks[i:i+2]
        job = a[1]['id']
        if (job in seen or b[1]['id'] != job or status(a[1]) != 'START' or
                status(b[1]) not in ('COMPLETE', 'ERROR')):
            raise ValueError('broken attempt')
        seen.add(job)
        if job in ('economics08a', 'retained08a'):
            key, phase = 'S2-series08', 'audit'
        else:
            match = re.fullmatch('([rv])([0-9]{3})[a-z]', job)
            if not match:
                raise ValueError('unknown attempt')
            key = 'S2-' + match[2]
            phase = 'calc' if match[1] == 'r' else 'verify'
            ok[(key, phase)] += status(b[1]) == 'COMPLETE'
        yield entry(header, key, job, phase, a, b)
    if len(ok) != 80 or set(ok.values()) != {1}:
        raise ValueError('expected one complete pair per round')


def s3(header):
    marks = header['marks']
    expected = ['START', 'PANEL', 'SIGNALS_AGREE'] + ['PAIR_AGREES'] * 12 + ['COMPLETE']
    if [status(m) for _, m in marks] != expected:
        raise ValueError('unexpected pair timeline')
    key = 'S3-' + Path(header['path']).stem[3:]
    for label, a, b in [('panel', 0, 1), ('signals', 1, 2), ('pairs', 2, 14), ('end', 14, 15)]:
        yield entry(header, key, label, 'paired', marks[a], marks[b])


def s56(header):
    path = header['path']
    marks = header['marks']
    a, b = marks[0], marks[-1]
    if path.endswith('_COUNT_01.json'):
        yield entry(header, path[:2] + '-' + path[2:4], 'count', 'audit', a, b)
        return
    strategy, module, filename = path.split('/')
    if module.startswith('peer'):
        strategy = 'S' + module[-3]
    number = SIX[module] if module in SIX else module[-2:]
    key, job = strategy + '-' + number, Path(filename).stem
    if status(a[1]) != 'START' or status(b[1]) not in (
            'SUCCESS', 'PASS', 'ERROR', 'OVER_LIMIT', 'STOP', 'FIT', 'FITS'):
        raise ValueError('unknown execution boundary ' + path)
    internal = b[1].get('elapsed', b[1].get('seconds', ''))
    if module.startswith('peer'):
        phase = 'verify'
    elif module.startswith('audit') or job.startswith('audit'):
        phase = 'audit'
    elif job.startswith(('summary', 'published')):
        phase = 'publication'
    elif job.startswith('pair') and not job.startswith('pair_audit'):
        phase = 'verify'
    else:
        phase = 'prep'
    if job.startswith('study5') and '_R_' in job:
        expected = [('STEP', role) if step < 28 else ('PUBLISHED', role)
                    for role in ('author', 'independent') for step in range(29)]
        if [(status(m), m.get('role')) for _, m in marks[1:-1]] != expected:
            raise ValueError('unverified role boundaries')
        yield entry(header, key, job + '_author', 'calc', a, marks[29])
        yield entry(header, key, job + '_independent', 'verify', marks[29], marks[58])
        yield entry(header, key, job + '_compare', 'audit', marks[58], b)
        # Whole-run elapsed is a second clock, never add it to the UTC slices.
        yield entry(header, key, job, 'reference', a, b, internal)
    else:
        yield entry(header, key, job, phase, a, b, internal)


def intervals(headers):
    for header in headers:
        items = header['marks']
        path = header['path']
        timestamps = [micros(stamp(m)) for _, m in items if stamp(m)]
        if timestamps and (len(timestamps) != header['size'] or timestamps != sorted(timestamps)):
            raise ValueError('partial or decreasing UTC sequence')
        if not items or items[0][0] != 1 or items[-1][0] != header['size']:
            raise ValueError('missing boundaries ' + path)
        yield from {'S2': s2, 'S3': s3}.get(path[:2], s56)(header)


def summarize(mark, ledger):
    key = mark['key']
    jobs = [r for r in ledger if r['key'] == key and r['phase'] != 'reference']
    measured = [(r['phase'], *bounds(r)) for r in jobs if r['start_utc']]
    left, right = bounds(mark)
    parts, parallel = partition(left, right, measured)
    covered = union([(a, b) for _, a, b in measured])
    if parts.get('unknown', 0) + covered != right - left:
        raise ValueError('lost time')
    row = dict(key=key, closed=mark['closed'], start_utc=mark['start_utc'], end_utc=mark['end_utc'],
               window_s=sec(right - left), located_s=sec(covered) if measured else '',
               unlocated_s=sec(right - left - covered), overlap_s=sec(parallel) if measured else '')
    for phase in PHASES:
        spans = [(a, b) for label, a, b in measured if label == phase]
        row[phase + '_s'] = sec(union(spans)) if spans else ''
    row.update(timed=len(measured),
               duration_only=sum(not r['start_utc'] and r['internal_s'] != '' for r in jobs),
               no_time=sum(not r['start_utc'] and r['internal_s'] == '' for r in jobs))
    return row
