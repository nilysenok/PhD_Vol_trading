"""Precommitted checkpoints after 339 and 349. Only signed public summaries.
Same 49 draws, no fitting, no selection and no reading of trade inputs."""
from datetime import datetime, timezone
from fractions import Fraction
from math import fsum
from pathlib import Path
import json
import os
import re
import sys

from audit_information import HERE, inputs, S3, PLANS, need, HASH
from audit_resampling import draws, inspect
from audit_blocks319 import bounds
from audit_extend329 import old, extend

BASE='118be70ca464f5cbf03e3ec6b20967652357248ee44c45b686c2c3fed8576b26'
MIX='642e234f8ed5fe71cf4002d86791dbf4bcf82463ff9a652af8de74b38c07b34d'
CLOSE={339:4934,349:5247}
TIMING='7bb9cd36f087bd0634018a067875e9253908d18da4397b2a204dba0f8a441c61'
PARTS={339:((330,339),(330,337),(338,339)),
       349:((330,349),(338,343),(344,347),(348,349),(340,349))}


def labels(n):
    need(330<=n<=349,'range')
    terms=('close','next','entry','exit','both','main_double_fee','both_double_fee')
    common=[k+'_'+v for k in 'ABC' for v in terms]+list('DEFGIJ')
    extra=['mix_'+k for k in ('DG','EI','FJ')] if 338<=n<=343 else []
    if n==345:
        extra.append('A_main_signal_to_reentry')
    return common+extra


def signed(load,n):
    expected=labels(n)
    m=f'views{n}_01.json'
    raw=load(S3+m)
    if n==345:
        need(HASH(raw)==TIMING,'timing registration')
    a=json.loads(raw)
    need(a==dict(number=n,attempt='01',family='internal',role='S3_development',
                 spec={},previews=expected,ordinary=list('ABC')),'view identity')
    start,*_,end=map(json.loads,load(S3+f'log{n}.jsonl').splitlines())
    need(start['event']=='START' and start['number']==n and start['attempt']=='01' and
         start['external']==a and start['files'][m]==HASH(raw) and
         start['files']['PLAN.csv']==PLANS[S3],'start')
    if n==338:
        need(start['files']['mix7.py']==MIX,'frozen mix')
    need(end['event']=='COMPLETE','terminal')
    return load(S3+f'out{n}.json',end['result']),len(expected)


def previous(load,samples):
    original,w=old(load,samples)
    rows=list(map(json.loads,load('extend329_01.jsonl',BASE).splitlines()))
    last=rows[-1]
    need(last['event']=='PASS' and last['calls']==0 and last['extended']==4628 and
         last['verified']==150 and last['valid']==5 and last['proof_780'],'receipt 329')
    result={}
    for v in rows:
        if v['event']!='EXACT':
            continue
        key=v['group']
        need(key not in result and original[key]==v['previous'] and v['holds'] and
             v['combined']==max(original[key],v['additional'])<0,'old bound')
        result[key]=v['combined']
    need(result.keys()==w.keys(),'prior groups')
    return result,w


def check_path(data):
    pair=[]
    for h,size in (('h1',48),('h2',36)):
        c=data['coverage'][h]
        p=c['series']
        need(len(p)==len(c['affected'])==size and
             all(z or not x for x,z in zip(p,c['affected'])),'mask')
        need(abs(fsum(p)-data['trading_delta_pp']['main'][h])<1e-10,'total')
        pair.append(p)
    return pair


def audit(load,emit,limit):
    samples=draws()
    before,w=previous(load,samples)
    count=4628
    group={}
    monthly=[]
    for n in range(330,limit+1):
        raw,extra=signed(load,n)
        count+=extra+3
        candidates=json.loads(raw)['candidates']
        exact=json.loads(raw,parse_float=Fraction)['candidates']
        need(set(candidates)==set('ABC'),'candidate')
        for k,r in candidates.items():
            need(r['extended_dsr']['N']==count,'extended count')
            name=str(n)+k
            group[name]=check_path(r['controls']['K0'])
            p=exact[k]['controls']['K0']['coverage']
            monthly.append(p['h1']['series']+p['h2']['series'])
            emit('CHECK',name=name,extended=count,**inspect(r,samples,minimum=True))
    need(len(monthly)==3*(limit-329) and count==CLOSE[limit],'totals')
    for first,last in PARTS[limit]:
        subset={k:g for k,g in group.items() if first<=int(k[:-1])<=last}
        result=bounds(subset,samples)
        emit('LIMIT',first_round=first,last_round=last,
             **{k:v for k,v in result.items() if k not in ('names','witness')})
    held=0
    for proof in extend(before,w,monthly):
        held+=proof['holds']
        emit('EXACT',**proof)
    emit('PASS',verified=len(monthly)*5,valid=held,proof=(held==5),
         paths=780+len(monthly),extended=count)


def run(ref,last,trial):
    limit=int(last)
    need(limit in CLOSE and re.fullmatch('[a-f0-9]{40}',ref) and
         re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'extend{limit}_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  calls=0,**fields),sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        pins={p:HASH((HERE/p).read_bytes()) for p in (Path(__file__).name,'audit_information.py',
              'audit_resampling.py','audit_blocks319.py','verify_hull319.py','audit_extend329.py')}
        emit('START',ref=ref,code=pins,prior=BASE,limit=limit)
        try:
            audit(inputs(ref,emit),emit,limit)
        except BaseException as e:
            emit('STOP',error=repr(e)[:160])
            raise


if __name__=='__main__':
    run(*sys.argv[1:])
