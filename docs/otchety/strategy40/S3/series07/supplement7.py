"""Descriptive overlap, spending and loss counts in already registered summaries."""
import csv
from datetime import datetime
import json
from statistics import median
import sys
from decade7 import HERE,group,sha


def summarize(lo,hi):
    registry=list(csv.DictReader((HERE/'RESULTS.csv').open()))
    assert 310<=lo<=hi<=309+len(registry)
    times=[]
    lines={}
    for n in range(lo,hi+1):
        p=registry[n-310]
        source=HERE/p['report']
        assert sha(source)==p['report_sha256']
        report=source.read_text().splitlines()
        log=list(map(json.loads,(HERE/f'log{n}.jsonl').read_text().splitlines()))
        raw=HERE/f'out{n}.json'
        assert log[-1]['event']=='COMPLETE' and log[-1]['result']==sha(raw)
        output=json.loads(raw.read_text())
        timing=list(map(json.loads,(HERE/f'time/round{n}.jsonl').read_text().splitlines()))
        assert timing[0]['phase']=='docs' and timing[-1]['phase']=='done'
        start,end=[datetime.fromisoformat(timing[k]['utc']) for k in (0,-1)]
        times.append((start,end))
        for key in 'ABC':
            v=output['candidates'][key]
            table=report[report.index(next(t for t in report if t.startswith('| Идея | Шарп |'))):]
            assert table[2+ord(key)-65].startswith(f'| {key} |')
            cols=table[2+ord(key)-65].split('|')
            [ledger]=group(report[:14],key,lambda p:len(p)==12)
            h=group(report,key,lambda p:len(p)==12 and p[2]=='H')
            paid=group(report,key,lambda p:len(p)==5 and p[1]=='H' and p[2] in ('h1','h2'))
            assert len(h)==len(paid)==2
            lines[str(n)+key]=dict(months=tuple(int(x[7]) for x in h),
                cells=sum(int(x[7]) for x in h),joint=int(cols[8]),corr=float(cols[9]),
                exposure=float(cols[7].replace(',','.')),omit5=float(ledger[4].replace(',','.')),
                idle=int(ledger[6]),both=min(float(x[3]) for x in paid)>0,
                equal=min(float(x[4]) for x in paid)>0,delta=sum(float(x[3]) for x in paid),
                u6=len(v['u6']['blocked']))
    gaps=[(t-s).total_seconds() for (_,s),(t,_) in zip(times,times[1:])]
    assert all(v>=0 for v in gaps)
    print(lo,hi,'span, gaps', (times[-1][1]-times[0][0]).total_seconds(),sum(gaps))
    for k in ('cells','joint','corr','exposure','omit5','idle','delta','u6'):
        values=sorted((r[k],name) for name,r in lines.items())
        print(k,values[0],median(a for a,name in values),values[-1])
    print('same both',[name for name,r in lines.items() if not r['cells']])
    print('same one',sum(not min(r['months']) for r in lines.values()))
    print('lower, lower both, lower equal, lower + net positive',
          *[sum(r['joint']<564 and ok(r) for r in lines.values()) for ok in
            (lambda r:True,lambda r:r['both'],lambda r:r['equal'],lambda r:r['delta']>0)])
    print('both and equal',[name for name,r in lines.items() if r['both'] and r['equal']])
    print('without U6',sum(r['u6']==0 for r in lines.values()))


if __name__=='__main__':
    summarize(*map(int,sys.argv[1:]))
