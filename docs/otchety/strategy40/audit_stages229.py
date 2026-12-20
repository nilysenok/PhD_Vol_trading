"""Audit the fourth S3 series, including how often each paired draw sees two peak months. No fitting and no new trades."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import re
import sys

from audit_resampling import draws, resample
from audit_stages189 import stages
from audit_trend import HERE, need, signed, source_folder

from audit_progress225 import records as earlier
import numpy as np


PINS = {
    'development_22':'f2ec65b80d85637259539ea53bdc5ac4fc60fcd061713cb15fd231e1bb99f3eb',
    'trend229_01':'1be8da72ad424873b0c0c2e47e152026b45cb5018df216089ebb1a9dd844ea2d',
    'resample229_01':'4dddd6f27afd6b85ddf50264dfe8a888dd9c9623182aba44b7b4143716ca600c',
    'reversal329_01':'bafe12f967fa46602aff9d032500637c096189b0b8e50cc2f7889c333c61b997',
    'stages225_01':'10f46cf94c00d5f22637af65475090739be4c54e86a7f9c7766a19f9be24e2dd',
}


def records(key, prior=None):
    rows = list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS',key)
    for row in rows:
        row.pop('utc',None)
    current = rows[1:-1]
    if prior:
        old=earlier(prior)
        need(current[:len(old)]==old and len(current)>len(old),prior)
    return current


def occurrences(starts, n, month):
    """Count overlapping, circular three-month blocks containing a calendar month."""
    need(n>=3 and 0<=month<n and starts.ndim==2 and starts.dtype.kind in 'iu'
         and np.all((starts>=0)&(starts<n)), 'block range')
    return (((month-starts.astype(np.int64))%n)<3).sum(axis=1)


def split_counts(fail, first, last):
    need(first.shape==last.shape==fail.shape and fail.dtype.kind=='b', 'paired draws')
    groups = {}
    for key,mask in {'neither':(first==0)&(last==0), 'early':(first>0)&(last==0),
                     'late':(first==0)&(last>0), 'both':(first>0)&(last>0)}.items():
        groups[key] = [int(mask.sum()),int((mask&fail).sum())]
    need(sum(v[0] for v in groups.values())==len(fail)
         and sum(v[1] for v in groups.values())==int(fail.sum()),'partition')
    return groups



def audit(emit):
    blocks={(r['strategy'],r['series']):r for r in records('development_22')}
    for old in earlier('development_21'):
        need(blocks[old['strategy'],old['series']]['rows'][:len(old['rows'])]==old['rows'],'prior')
    block=blocks['S3',4]
    rev=records('reversal329_01','reversal325_01')
    s2={r['key']:r for r in rev if r['event']=='CHECKED'}
    group=blocks['S2',7]['rows']
    need(len(s2)==816 and len(group)==96,'S2 scope')
    any_target=[r for r in group if any(r['hits'])]
    emit('S2',thresholds=blocks['S2',7]['summary']['hits'],adequate=sum(x['powered'] for x in s2.values()),
         any_target=[r['id'] for r in any_target],losses=sum(r['metrics'][1]<0 for r in any_target),
         adequate_target=[r['id'] for r in any_target if s2[r['id']]['powered']],
         highest=[max((r['metrics'][j],r['id']) for r in group) for j in range(4)])
    data={r['id']:r for r in block['rows']}
    need(len(data)==len(block['rows'])==120,'scope')
    trend=records('trend229_01','trend225_01')
    checks={r['key']:r for r in trend if r['event']=='VERIFIED' and r['key'] in data}
    comparisons={(r['key'],r['control']):r for r in trend if r['event']=='CONTROL'}
    counts,keep=stages({k:r['hits'] for k,r in data.items()},comparisons)
    samples={r['number']:r for r in records('resample229_01','resample225_01') if r['number']>=190}
    need(set(samples)==set(range(190,230)),'resample inventory')
    selected=[]
    omissions=[]
    for k in keep:
        fail=set(data[k]['fails'])
        need(('U6' in fail)==(checks[k]['duplicates']>0),'similarity')
        if not fail.intersection({'K0_omit_year','K0_omit_ticker'}):
            omissions.append(k)
            if 'U6' not in fail:
                selected.append(k)
    prior=records('stages225_01')
    need(prior[0]['selected']==[k for k in selected if int(k[:-1])<=225],'selection change')
    prior_rows={r['key']:r for r in prior[1:]}
    stats=[(samples[int(k[:-1])]['values'][k[-1]]['nonpositive'],k)
           for k,r in data.items() if all(r['hits'])]
    counts.extend([len(omissions),len(selected),
                   sum(v<5 and k in selected for v,k in stats)])
    emit('SCREEN',counts=counts,selected=selected,low=min(stats),high=max(stats),
         thresholds=block['summary']['hits'])
    trials=draws()
    frequencies=[occurrences(s,n,j) for s,n,j in zip(trials,(48,36),(21,32))]
    for k in selected:
        n=int(k[:-1])
        r=samples[n]
        need(r['pin']==data[k]['pin'],'identity')
        result=json.loads(signed(source_folder(n)/f'out{n}.json',r['pin']))['candidates'][k[-1]]
        monthly=result['controls']['K0']['coverage']
        flags=[]
        reduced=[]
        # These calendar months were identified on the preceding three series.
        for part,seed,omit in zip(('h1','h2'),trials,(21,32)):
            row=monthly[part]
            values=row['series']
            need(abs(fsum(values)-comparisons[k,'K0'][part]['main'])<1e-10,'monthly sums')
            reduced.append(fsum(v for j,v in enumerate(values) if j!=omit))
            flags.append(resample(values,row['affected'],seed)<=0)
        first,last=flags
        either=int((first|last).sum())
        need(either==r['values'][k[-1]]['nonpositive'],'union')
        row=dict(key=k,prior_months_removed=reduced,first=int(first.sum()),
                 last=int(last.sum()),both=int((first&last).sum()),either=either)
        if k in prior_rows:
            need(prior_rows[k]==dict(row,event='SPLIT',calls=0),'prior split')
        emit('SPLIT',**row,by_presence=split_counts(first|last,*frequencies))


if __name__=='__main__':
    target,=sys.argv[1:]
    need(re.fullmatch('stages229_[0-9]{2}[.]jsonl',target),'new receipt')
    with (HERE/target).open('x') as out:
        def log(event,**values):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **values),sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',sources=PINS,code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            (Path(__file__).name,'audit_stages189.py','audit_progress217.py',
             'audit_progress225.py','audit_resampling.py','audit_trend.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',reason=str(e)[:160])
            raise
        log('PASS')
