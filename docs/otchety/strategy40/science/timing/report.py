"""Reproduce the timing tables from the signed extracts, without reopening original journals."""

import argparse
import json

from capture import digest, manifest
from clockwork import micros, sec, union
from ledger import intervals, summarize
from metadata import BASE, HERE, SOURCES_SHA, log, markers
from nested import FIRST, HEADERS
from windows import batches, bounds, concurrent, metrics, table

SECOND = 'e0cb750ceb2edf6c963853bac9feeea687b76e34165a2645210c81a7a97a752f'


def read(name, sha):
    raw = (HERE / name).read_bytes()
    if digest(raw) != sha:
        raise ValueError(f'changed extract {name}')
    return list(map(json.loads, raw.splitlines()))


def require(condition):
    if not condition:
        raise ValueError('failed timing integrity check')


def inputs():
    source = manifest()
    first = read('capture01/events.jsonl', FIRST)
    second = read('receipts01.jsonl', SECOND)
    for check, phase, size in [(first, 'PIN', 107), (second, 'HEADER', 7)]:
        require([r['event'] for r in check] == ['START'] + [phase] * size + ['SUCCESS'])
        require(all(r['calls'] == 0 for r in check))
        require(check[0]['revision'] == BASE and check[-1]['count'] == size)
    require(first[0]['sources_sha256'] == SOURCES_SHA)
    require(second[0]['pins'] == FIRST)
    for path, sha in dict(first[0]['code'], **{'nested.py': second[0]['code']}).items():
        require(digest((HERE / path).read_bytes()) == sha)
    require([{k: r[k] for k in ('path', 'git_blob')} for r in first[1:-1]] == source)
    require({r['path']: r['sha256'] for r in first[1:-1] if r['path'] in HEADERS}
            == second[0]['sources'])
    require(set(r['path'] for r in second[1:-1]) == set(HEADERS))
    require(all(v in ('author', 'independent') for r in second[1:-1] for _, v in r['marks']))
    times = read('capture01/times.jsonl', first[-1]['times'])
    stamps = read('capture01/commits.jsonl', first[-1]['commits'])
    require([r['path'] for r in times] == [r['path'] for r in source])
    require(stamps == list(markers()))
    return stamps, times


def transitions(marks):
    """First commits of permit files. No claim about activity between them."""
    ids = {m['key']: m for m in marks}
    paths = {}
    for name, sha, at in log('S[56]0[456]*_01.json', True):
        group = name[:2] + '-' + name[2:4]
        label = name[5:-8]
        if label not in ('author', 'independent', 'COUNT', 'pair',
                         'analysis_author', 'analysis_independent'):
            continue
        paths.setdefault(group, []).append((label, sha, at))
    require(set(paths) == {'S5-04', 'S5-05', 'S5-06', 'S6-04', 'S6-05'})
    for key in sorted(paths):
        points = list(reversed(paths[key]))
        order = ['author', 'independent', 'COUNT', 'pair']
        if key.startswith('S6'):
            order.extend(['analysis_author', 'analysis_independent'])
        require([p[0] for p in points] == order)
        m = ids[key]
        points.insert(0, ('card', m['start_id'], m['start_utc']))
        points.append(('register' if m['closed'] else 'cut', m['end_id'], m['end_utc']))
        for (start, sha, a), (finish, endsha, b) in zip(points, points[1:]):
            require(micros(a) <= micros(b))
            yield dict(key=key, start=start, end=finish, from_id=sha, to_id=endsha,
                       from_utc=a, to_utc=b, gap_s=sec(micros(b) - micros(a)))


def located(jobs, group):
    keys = {m['key'] for m in group}
    return [bounds(job) for job in jobs if job['key'] in keys and job['start_utc']
            and job['phase'] != 'reference']


def build(marks, headers):
    jobs = list(intervals(headers))
    require({r['key'] for r in jobs} == {m['key'] for m in marks} | {'S2-series08'})
    require({r['source'] for r in jobs} == {h['path'] for h in headers})
    detail = [summarize(m, jobs) for m in marks]
    summary = []
    for group in batches(marks):
        sample = metrics(group)
        sample['located_s'] = sec(union(located(jobs, group)))
        summary.append(sample)
    stats = concurrent(marks)
    closed = [m for m in marks if m['closed']]
    stats.update(windows=len(closed), sources=len(headers),
                 located_s=sec(union(located(jobs, closed))))
    return {'intervals.csv': table(jobs), 'rounds.csv': table(detail),
            'groups.csv': table(summary), 'commits.csv': table(list(transitions(marks))),
            'overall.csv': table([stats])}


def run(create):
    print('START', 'calls=0', FIRST, SECOND, flush=True)
    tables = build(*inputs())
    if create:
        if any((HERE / f).exists() for f in tables):
            raise FileExistsError('published tables must not be overwritten')
        for filename, raw in tables.items():
            (HERE / filename).write_bytes(raw)
    for filename, raw in tables.items():
        require((HERE / filename).read_bytes() == raw)
        print(filename, len(raw.splitlines()) - 1, digest(raw))
    print('PASS', tables['overall.csv'].decode().strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create', action='store_true')
    run(parser.parse_args().create)
