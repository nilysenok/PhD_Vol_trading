"""Evaluate the five frozen constraints on another 30 cash paths. No new optimization."""
from datetime import datetime, timezone
from fractions import Fraction
from math import fsum
import json
import os
from pathlib import Path
import re
import sys

from audit_information import HERE, inputs, S3, PLANS, need, HASH
from audit_resampling import draws, inspect
from audit_blocks319 import bounds
from verify_hull319 import RECEIPT, shares, charge

PROOF='74553c349c58744339a9e82ff762d10ba5171bf563b14029c2ddfe959b0db9a0'
PRIOR='fd551fe5826d39b669daa4717edf44a4d5f7a5170047f8243302389a9e48bc2d'
STOPS={324:'c852f897acd487c2024f1913500563348faf78378418a51df8ee1ad53e2ae6e8',
       327:'3faff0d85254bd0e1be005968871e562225649f48f807615403414174e552592'}


def account(n):
    need(320<=n<=329,'period')
    family='cbr' if n==320 else 'fomc' if n<=323 else 'index' if n<=326 else 'bank'
    previews=49 if n in (321,324) else 71 if n in (327,328) else 27
    return family,previews,2 if n in STOPS else 1


def signed(load,n):
    family,size,tries=account(n)
    for i in range(1,tries+1):
        m=f'views{n}_{i:02}.json'
        raw=load(S3+m)
        a=json.loads(raw)
        stop=i<tries
        name=f'log{n}_01_STOP.jsonl' if stop else f'log{n}.jsonl'
        first,*rest,end=map(json.loads,load(S3+name,STOPS[n] if stop else None).splitlines())
        need(first['event']=='START' and first['number']==n==a['number'] and
             first['attempt']==a['attempt']==f'{i:02}' and first['external']==a and
             first['files'][m]==HASH(raw) and first['files']['PLAN.csv']==PLANS[S3],'start')
        need(a['family']==family and len(set(a['previews']))==len(a['previews'])==size,'account')
        need(end['event']==('STOP' if stop else 'COMPLETE'),'terminal')
        if stop:
            need(not any(r['event']=='PAIR_AGREES' for r in rest),'primary repeat')
    return load(S3+f'out{n}.json',end['result']),size*tries


def old(load,samples):
    log=list(map(json.loads,load('blocks319_01.jsonl',PRIOR).splitlines()))
    need(log[-1]['event']=='PASS' and log[-1]['previews']==336,'previous')
    records=list(map(json.loads,load('hull319_01.jsonl',RECEIPT).splitlines()))
    verified=list(map(json.loads,load('proof319_01.jsonl',PROOF).splitlines()))
    need(verified[-1]['event']=='PASS' and verified[-1]['checks']==3750 and
         verified[-1]['distinct_draws']==49,'old proof')
    certs=[v for v in records if v['event']=='CERTIFICATE']
    done={v['group']:v['maximum'] for v in verified if v['event']=='VERIFIED'}
    need(len(certs)==5 and set(done)=={6,11,13,14,18},'group count')
    seen=set()
    weights={}
    for c in certs:
        key=c['group']
        need(done[key]==c['maximum']<0,'old bound')
        weights[key]=shares(c,samples,seen)
    need(len(seen)==49 and len(weights)==5,'disjoint')
    return done,weights


def extend(previous,weights,monthly):
    need(len(monthly)>0 and set(previous)==set(weights),'scope')
    for key,vector in weights.items():
        next_upper=max(charge(x,vector)[0] for x in monthly)
        combined=max(previous[key],next_upper)
        yield dict(group=key,previous=previous[key],additional=next_upper,combined=combined,
                   per_month=str(Fraction(combined,sum(vector)*10**9)),holds=combined<0)


def audit(load,emit):
    samples=draws()
    previous,weights=old(load,samples)
    group={}
    monthly=[]
    views=336
    for n in range(320,330):
        raw,extra=signed(load,n)
        views+=extra
        count=3710+(n-309)*3+views
        candidates=json.loads(raw)['candidates']
        exact=json.loads(raw,parse_float=Fraction)['candidates']
        need(set(candidates)==set('ABC'),'candidate')
        for k,r in candidates.items():
            need(r['extended_dsr']['N']==count,'extended count')
            result=inspect(r,samples,minimum=True)
            data=r['controls']['K0']
            delivery=[]
            for h in ('h1','h2'):
                c=data['coverage'][h]
                path=c['series']
                need(len(path)==len(c['affected']) and
                     all(z or not x for x,z in zip(path,c['affected'])),'mask')
                need(abs(fsum(path)-data['trading_delta_pp']['main'][h])<1e-10,'total')
                delivery.append(path)
            name=str(n)+k
            group[name]=delivery
            p=exact[k]['controls']['K0']['coverage']
            monthly.append(p['h1']['series']+p['h2']['series'])
            emit('CHECK',name=name,extended=count,**result)
    need(len(monthly)==30 and views==858 and count==4628,'totals')
    for first,last in ((320,329),(321,323),(324,326),(327,329)):
        subset={k:g for k,g in group.items() if first<=int(k[:-1])<=last}
        result=bounds(subset,samples)
        emit('LIMIT',first_round=first,last_round=last,
             **{k:v for k,v in result.items() if k not in ('names','witness')})
    held=0
    for proof in extend(previous,weights,monthly):
        held+=proof['holds']
        emit('EXACT',**proof)
    emit('PASS',verified=30*5,valid=held,proof_780=(held==5),extended=count)


def run(ref,trial):
    need(re.fullmatch('[a-f0-9]{40}',ref) and re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'extend329_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  calls=0,**fields),sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        pins={p:HASH((HERE/p).read_bytes()) for p in (Path(__file__).name,'audit_information.py',
              'audit_resampling.py','audit_blocks319.py','verify_hull319.py')}
        emit('START',ref=ref,code=pins,receipt=RECEIPT,proof=PROOF)
        try:
            audit(inputs(ref,emit),emit)
        except BaseException as e:
            emit('STOP',error=repr(e)[:160])
            raise


if __name__=='__main__':
    run(*sys.argv[1:])
