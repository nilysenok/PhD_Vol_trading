"""Local observer. Records explicit events only. No imports of strategy code."""

import argparse
import fcntl
import json
import os
import re
import time
from pathlib import Path

from clockwork import micros, partition, sec, utc_now

PHASES = ('calc', 'verify', 'docs', 'wait', 'build', 'other')
ACTIONS = ('open', 'start', 'done', 'error', 'close', 'show')
HOME = Path(__file__).resolve().parent / 'marks'


def check_id(job):
    if not re.fullmatch('[a-z][a-z0-9_-]{0,40}', job):
        raise ValueError('expected a short lowercase job label')


def report(key, records):
    if not records:
        raise ValueError('no opening mark')
    previous = records[0]['mono_ns']
    first = micros(records[0]['utc'])
    last = first
    seen, active, spans, errors = set(), {}, [], []
    closed = False
    drift = 0
    for index, row in enumerate(records, 1):
        action, at, mono = row['event'], micros(row['utc']), row['mono_ns']
        if (closed or row['round'] != key or row['seq'] != index or
                mono < previous or at < last):
            raise ValueError('order, id, clock or reboot')
        drift = max(drift, abs((at - first) * 1000 - (mono - records[0]['mono_ns'])))
        previous, last = mono, at
        args = row['args']
        if index == 1:
            if action != 'open' or args:
                raise ValueError('start with open')
        elif action == 'start':
            phase, job = args
            check_id(job)
            if job in seen or phase not in PHASES:
                raise ValueError('duplicate label or unknown phase')
            active[job] = phase, at
            seen.add(job)
        elif action in ('done', 'error'):
            job, = args
            if job not in active:
                raise ValueError('job is not open')
            phase, start = active.pop(job)
            spans.append((phase, start, at))
            if action == 'error':
                errors.append(job)
        elif action == 'close' and not active and not args:
            closed = True
        else:
            raise ValueError('unexpected action or open jobs')
    parts, parallel = partition(first, last, spans)
    totals = {phase: sum(us for phases, us in parts.items() if phase in phases.split('+'))
              for phase, _, _ in spans}
    return {'round': key, 'through': records[-1]['utc'], 'closed': closed,
            'active_excluded': sorted(active), 'errors': errors,
            'elapsed_s': sec(last - first), 'unknown_s': sec(parts.get('unknown', 0)),
            'covered_s': sec(last - first - parts.get('unknown', 0)),
            'parallel_s': sec(parallel), 'wait_only_s': sec(parts.get('wait', 0))
            if 'wait' in totals else None,
            'phase_unions_s': {k: sec(totals[k]) if k in totals else None for k in PHASES},
            'exclusive_sets_s': {k: sec(v) for k, v in parts.items()},
            'max_clock_delta_s': drift / 1e9}


def record(key, action, args, folder=HOME):
    if not re.fullmatch(r'S[2356]-[0-9]{2,6}', key):
        raise ValueError('expected S2-378, S3-270, S5-06 or S6-06')
    path = folder / (key + '.jsonl')
    if action == 'open':
        folder.mkdir(exist_ok=True)
        mode = 'x+'
    else:
        mode = 'r' if action == 'show' else 'r+'
    with path.open(mode, encoding='utf-8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        rows = [json.loads(line) for line in stream]
        if action == 'show':
            return report(key, rows)
        row = dict(seq=len(rows) + 1, round=key, event=action, args=args,
                   mono_ns=time.monotonic_ns(), utc=utc_now())
        result = report(key, rows + [row])
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(row, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key')
    parser.add_argument('action', choices=ACTIONS)
    parser.add_argument('args', nargs='*', help='start PHASE JOB, done JOB, error JOB')
    options = parser.parse_args()
    if options.action in ('show', 'open') and options.args:
        parser.error('unexpected arguments')
    output = record(options.key, options.action, options.args)
    print(json.dumps(output if options.action in ('show', 'close') else output['through']))
