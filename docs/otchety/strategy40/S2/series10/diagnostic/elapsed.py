"""Reconcile elapsed intervals to exact role timestamps, including retries."""
from collections import Counter,defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
PHASES=('card','code','test','screen','run','audit','wait','report','review')


def intervals(start,end):
    phases=list(csv.DictReader((ROOT/'ELAPSED.csv').open()))
    rows=[(int(r['round']),r['phase'],int(r['utc_s'])) for r in phases if start<=int(r['round'])<=end]
    assert len(rows)>1 and rows[-1][1] in ('end','reviewed')
    out=defaultdict(Counter)
    unmarked=overlap=0
    for (n,role,a),(next_n,stage,b) in zip(rows,rows[1:]):
        if role in ('end','reviewed'):
            assert (stage=='card' and next_n==n+1) or (stage=='review' and next_n==n)
            unmarked+=max(0,b-a)
            overlap+=max(0,a-b)
            continue
        assert role in PHASES and n==next_n and a<=b
        out[n][role]+=b-a
    assert set(out)==set(range(start,end+1))
    elapsed=rows[-1][-1]-rows[0][-1]
    assert sum(sum(row.values()) for row in out.values())+unmarked-overlap==elapsed
    return out,dict(elapsed=elapsed,gaps=unmarked,overlap=overlap)


def attempts(start,end):
    journal=map(json.loads,(ROOT/'journal.jsonl').read_text().splitlines())
    active=None
    totals=Counter()
    for r in journal:
        stamp=datetime.fromisoformat(r['utc']).timestamp()
        if r['state']=='START':
            assert active is None
            active=(r['id'],r['number'],r['role'],stamp)
        else:
            assert r['state'] in ('COMPLETE','ERROR')
            key,n,role,opened=active
            assert key==r['id'] and opened<=stamp
            if start<=n<=end:
                totals[role]+=stamp-opened
                totals[r['state']]+=1
            active=None
    assert active is None or active[1]>end
    return totals


if __name__=='__main__':
    lo,hi=map(int,sys.argv[1:])
    rows,summary=intervals(lo,hi)
    total=Counter()
    for n,t in rows.items():
        total.update(t)
        print(n,sum(t.values()),*[t[k] for k in PHASES])
    print(*PHASES)
    print(sum(total.values()),*[total[k] for k in PHASES],summary)
    print('Within journal',dict(attempts(lo,hi)))
