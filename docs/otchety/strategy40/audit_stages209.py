"""Audit the first 20 S3 questions of series 04. No fitting and no new trades."""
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

PINS = {
    'trend209_01':'438b12b769bb44bcad08dd3c0ffb8e5b7b66bfa5465434151c896e4e24726417',
    'resample209_01':'40633f9c438a7c58d3c615c2e248f0f46e4e18d86d8245708bc62aa3a205190f',
    'development_19':'2839d54e0a8287a26cf64f330e7517603367fe07233701e0f28d354b9a1928e1'}


def rows(stem):
    log=list(map(json.loads,signed(HERE/(stem+'.jsonl'),PINS[stem]).splitlines()))
    need(log[0]['event']=='START' and log[-1]['event']=='PASS','previous checks')
    return log[1:-1]


def audit(emit):
    block,=[r for r in rows('development_19') if r['strategy']=='S3' and r['series']==4]
    data={r['id']:r for r in block['rows']}
    need(len(data)==len(block['rows'])==60,'scope')
    trend=rows('trend209_01')
    checks={r['key']:r for r in trend if r['event']=='VERIFIED' and r['key'] in data}
    comparisons={(r['key'],r['control']):r for r in trend if r['event']=='CONTROL'}
    counts,keep=stages({k:r['hits'] for k,r in data.items()},comparisons)
    samples={r['number']:r for r in rows('resample209_01') if r['number']>=190}
    need(set(samples)==set(range(190,210)),'resample inventory')
    selected=[]
    trials=draws()
    for k in keep:
        fail=set(data[k]['fails'])
        need(('U6' in fail)==(checks[k]['duplicates']>0),'similarity')
        if not fail.intersection({'K0_omit_year','K0_omit_ticker','U6'}):
            selected.append(k)
    emit('SCREEN',counts=counts,selected=selected)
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
        emit('SPLIT',key=k,prior_months_removed=reduced,first=int(first.sum()),
             last=int(last.sum()),both=int((first&last).sum()),either=either)


if __name__=='__main__':
    target,=sys.argv[1:]
    need(re.fullmatch('stages209_[0-9]{2}[.]jsonl',target),'new receipt')
    with (HERE/target).open('x') as out:
        def log(event,**values):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **values),sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',sources=PINS,code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            (Path(__file__).name,'audit_stages189.py','audit_resampling.py','audit_trend.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',reason=str(e)[:160])
            raise
        log('PASS')
