"""UTC boundaries and elapsed UTC between separate processes, one append-only file per trial."""
from datetime import datetime,timezone
from pathlib import Path
import collections
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parent
PHASES = 'docs code synthetic admission calculate verify analysis register wait done'.split()


def event(n,phase):
    assert phase in PHASES and n>=271
    path = ROOT/f'round{n}.jsonl'
    previous = [json.loads(v) for v in path.read_text().splitlines()] if path.exists() else []
    assert not previous or previous[-1]['phase']!='done'
    assert previous or phase=='docs' or (n==271 and phase=='code')
    now = time.monotonic_ns()
    rec = dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),clock_ns=now)
    if previous:
        rec['elapsed_s'] = (datetime.fromisoformat(rec['utc'])-
                            datetime.fromisoformat(previous[-1]['utc'])).total_seconds()
        assert rec['elapsed_s']>=0
    with path.open('a' if previous else 'x') as out:
        out.write(json.dumps(rec)+'\n')
        out.flush()
        os.fsync(out.fileno())
    if phase=='done':
        print(n,totals(previous+[rec]))


def totals(entries):
    counts = collections.Counter()
    for start,finish in zip(entries,entries[1:]):
        counts[start['phase']] += finish['elapsed_s']
    out = {k:round(counts[k],2) for k in PHASES[:-1]}
    out['total'] = round(sum(counts.values()),2)
    return out


if __name__=='__main__':
    event(int(sys.argv[1]),sys.argv[2])
