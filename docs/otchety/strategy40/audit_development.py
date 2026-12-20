"""Count development thresholds separately from the tests of a strategy modification."""
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

from audit_reversal import trace, signed
from audit_trend import saved
from check import ROOT, RESULT, TARGETS, table, evidence, require, sha


def series(folder, count, seen):
    records = table(folder/'RESULTS.csv',RESULT)[:count]
    digest = sha(folder/'PLAN.csv')
    require(1<=count<=40 and len(records)==count, 'incomplete request')
    for r in records:
        require(digest==r['plan_sha256'], 'plan')
        for k in ('report','verification'):
            pin = evidence(folder,r,k)
            require(pin not in seen, 'reused report')
            seen.add(pin)
    return records


def observations(name,count,number=1,seen=None):
    base_dir = ROOT/name
    require(name in ('S2','S3') and number>=1,'unknown series')
    for i in range(2,number+1):
        history = (base_dir/'REVIEW.md').read_text()
        require(sha(base_dir/'RESULTS.csv') in history and 'ANALYSIS.md' in history
                and len(table(base_dir/'RESULTS.csv',RESULT))==40,'unfinished series')
        link = '../REVIEW.md' if i==2 else f'../series{i-1:02d}/REVIEW.md'
        base_dir = ROOT/name/f'series{i:02d}'
        require(link in (base_dir/'ANALYSIS.md').read_text(),'prior review')
    records = series(base_dir,count,set() if seen is None else seen)
    if name=='S2':
        journal = list(map(json.loads,(base_dir/'journal.jsonl').read_text().splitlines()))
    first = (58 if name=='S2' else 70)+40*(number-1)
    for i,rec in enumerate(records,first):
        require(rec['report']==f'REPORT{i}.md' and rec['verification']==f'VERIFY{i}.md','sequence')
        if name=='S2':
            folder, pins = trace(rec,journal,base_dir)
            pin = pins['summary.json']
            result = json.loads(signed(folder/'summary.json',pin))
            require(result['number']==i and result['decision']==rec['decision'],'round')
            base = result['scenarios']['base']
        else:
            _, candidates, _, _, _ = saved(i)
            pin = sha(base_dir/f'out{i}.json')
        for tag in 'ABC':
            if name=='S2':
                data = base['arms'][tag]
                test = base['tests'][tag]
                metrics = [data['sharpe'],data['annual_pct'],-data['drawdown_pct'],data['positive_pct']]
                fails = sorted(k for k,v in test['checks'].items() if not v)
                supported = test['powered']
                admitted = test['effect']
            else:
                test = candidates[tag]
                data = test['metrics']['main']['full']
                metrics = [data[k] for k in ('sharpe','ret','dd','wr')]
                fails = sorted(set(test['fail']))
                supported = not test['insufficient']
                admitted = test['passes_numeric']
            require(all(map(math.isfinite,metrics)) and metrics[2]<=0 and 0<=metrics[3]<=100,'metrics')
            hits = [v>=goal for v,goal in zip(metrics,TARGETS[name])]
            if name=='S2':
                require(test['goals']==hits,'goal comparison')
            yield dict(id=str(i)+tag, pin=pin, status=rec['decision'], metrics=metrics, hits=hits,
                       reported_coverage=bool(supported), reported_numeric_pass=bool(admitted),fails=fails)


def summary(rows):
    full = [r for r in rows if all(r['hits'])]
    return dict(total=len(rows),hits=[sum(col) for col in zip(*(r['hits'] for r in rows))],
                distribution=Counter(sum(r['hits']) for r in rows), all_four=len(full),
                four_and_numeric=sum(r['reported_numeric_pass'] for r in full),
                numeric=sum(r['reported_numeric_pass'] for r in rows),
                fails=Counter(k for r in full for k in r['fails']).most_common(10),
                advance_rounds=len({r['id'][:-1] for r in rows if r['status']=='ADVANCE'}))


def schedule(counts):
    require(len(counts)>=2,'two strategies required')
    stages = []
    for index,count in enumerate(counts):
        name = ('S2','S3')[index%2]
        number = 1+index//2
        require(0<=count<=40 and (number>1 or count>0),name+' scope')
        if count:
            require(number==1 or counts[index-2]==40,name+' prior scope')
            stages.append((name,count,number))
    return stages


def run(s2,s3,target,next_s2=0,next_s3=0,third_s2=0,*later):
    require(re.fullmatch(r'development_[0-9]{2}\.jsonl',target),'new log needed')
    stages = schedule([s2,s3,next_s2,next_s3,third_s2,*later])
    with (ROOT/target).open('x') as out:
        def log(event,**data):
            when = datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=when,**data),allow_nan=False,sort_keys=True),
                  file=out,flush=True)
            os.fsync(out.fileno())
        pins = {k:sha(ROOT/k) for k in ('audit_development.py','audit_reversal.py','audit_trend.py','check.py')}
        log('START',code=pins,rounds=[s2,s3],next_s2=next_s2,next_s3=next_s3,third_s2=third_s2,
            stages=stages,cutoff='2021-12-30')
        try:
            seen = set()
            for name,count,number in stages:
                rows = list(observations(name,count,number,seen))
                result = summary(rows)
                log('VERIFIED',strategy=name,series=number,thresholds=TARGETS[name],rows=rows,summary=result)
                print(name,number,result)
            require(all(sha(ROOT/k)==v for k,v in pins.items()),'source drift')
            log('PASS')
        except BaseException as exc:
            log('ERROR',reason=str(exc)[:240])
            raise


if __name__=='__main__':
    require(len(sys.argv)>=4,'S2 S3 development_NN.jsonl [S2_series02 S3_series02 S2_series03 ...]')
    run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],*map(int,sys.argv[4:]))
