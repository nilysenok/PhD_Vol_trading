"""Identify peak-capital rejections using existing S3 summaries, without market reads."""
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
import re
import sys

from audit_trend import HERE, need, saved, sequence, signed, source_folder

TREND='ddcac0dd30c35a35299ceac9270c78d6634f923ef784a051f1f022fb794b08b9'
CAP='e834e579033fe69750b967e7476023bf8fe41061ae041b6ef5bd64fac204244c'
AXIS='0688677e56ac9d6ce58ddccc0fe3def3a15c4d4d74103fa73f9e50252df296cb'
MAIN=('main','entry','exit','both','main_double_fee','both_double_fee')
DIAGNOSTIC=('close','next')


def check_peak(row):
    peaks=row['daily_capital_peak']
    need(set(peaks)==set(MAIN+DIAGNOSTIC) and all(0<=v and math.isfinite(v)
         for v in peaks.values()),'coverage')
    high=sorted(k for k,v in peaks.items() if v>1+1e-12)
    need(bool(high)==('daily_capital' in row['fail']),'decision')
    return high


def axis():
    folder=source_folder(192)
    def evidence(name,pin):
        rows=list(map(json.loads,signed(folder/name,pin).splitlines()))
        need(rows[0]['event']=='START' and rows[-1]['event']=='COMPLETE','receipt')
        for k,v in rows[0]['files'].items():
            signed((folder/k).resolve(),v)
        return rows
    text=evidence('logCAP192.jsonl',CAP)[-1]['table']
    daily=evidence('logAXIS192.jsonl',AXIS)
    diag=daily[1]
    need(diag['day']=='2016-08-26' and diag['day'] in text,'day')
    found=re.findall(r'([A-Z]+) (\d+)/(\d+) \(([\d,]+)\)',text)
    hours=[0]*9
    fractions=[]
    for _,a,b,c in found:
        times=set(map(int,c.split(',')))
        need(0<int(a)==len(times)<=int(b)<=9 and 10<=min(times)<=max(times)<=18,'clock')
        fractions.append(Fraction(int(a),int(b)))
        for t in times:
            hours[t-10]+=1
    total=sum(fractions)/3
    need(total==Fraction(191,189) and abs(float(total)-diag['p'])<1e-14,'daily denominator')
    data=diag['simultaneous']
    need(hours==data['observed']==data['carried']==[3]*9 and sum(data['held'])==23,'common axis')
    need({r['key'] for r in daily[2:-1]}=={'K0','K1','H','A','B','C'} and
         all(h['days']==0 and abs(h['gap'])<1e-12 for r in daily[2:-1] for h in r['halves']),'main')
    return dict(observed=sum(hours),held=sum(data['held']),slots=27,diagnostic=str(total))


def audit(log):
    previous=list(map(json.loads,signed(HERE/'trend192_01.jsonl',TREND).splitlines()))
    need(previous[-1]['event']=='PASS','trend verification')
    expected=[r['key'] for r in previous if r['event']=='VERIFIED']
    keys=[]
    affected={}
    for n,fix in sequence(192,3,4):
        path,records,_,_,_=saved(n,fix)
        label=('Y' if fix=='Y' else 'X' if fix else '')+str(n)
        row={}
        for tag,item in sorted(records.items()):
            key=label+tag
            keys.append(key)
            failures=check_peak(item)
            if failures:
                affected[key]=failures
            row[tag]=item['daily_capital_peak']
        log('VERIFIED',batch=label,pin=sha256((path/'result.json').read_bytes()).hexdigest(),values=row)
    need(keys==expected and len(keys)==389,'history')
    log('PASS',affected=affected,variants=len(keys),axis=axis())


if __name__=='__main__':
    target,=sys.argv[1:]
    need(re.fullmatch(r'peak192_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',prior=TREND,cap=CAP,axis=AXIS,code={p:sha256((HERE/p).read_bytes()).hexdigest()
             for p in ('audit_peak192.py','audit_trend.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
