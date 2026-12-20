"""Necessary condition for mixtures of already published S3 cash paths, no selection."""
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil, fsum
import os
from pathlib import Path
import re
import sys
import numpy as np

from audit_information import HERE, inputs, S3, PLANS, need, HASH
from audit_resampling import draws, inspect

PRIOR='555b9fc9fec89d803ac67a3c87fe39fd4262ad3c8bb97134420180177ebad920'
SCALE=10**9
# Positive slack of one billionth of a point per month, even on exact grid points.
GAP=1


def rounded(values):
    z=[ceil(Fraction(x)*SCALE)+GAP for x in values]
    need(all(abs(k)<=10**14 for k in z),'integer bound')
    return np.asarray(z,dtype=np.int64)


def upper(values, starts):
    a=rounded(values)
    size=len(a)
    need(size in (36,48) and starts.dtype.kind in 'iu' and starts.ndim==2 and
         starts.shape[1]==size//3 and starts.min()>=0 and starts.max()<size,'blocks')
    return (a+np.roll(a,-1)+np.roll(a,-2))[starts].sum(axis=1)


def pack(grid, samples):
    need(len(grid)==len(samples)==2,'halves')
    top=[upper(path,starts) for path,starts in zip(grid,samples)]
    return np.stack(top)


def bounds(group, samples):
    need(group,'empty')
    envelope=np.maximum.reduce([pack(g,samples) for g in group.values()])
    bad=envelope<0
    union=bad.any(axis=0)
    # A list of five repeated samples is already a certificate for the fixed test.
    first=np.flatnonzero(union)[:5]
    witness=[]
    for i in first:
        h=int(np.argmin(envelope[:,i]))
        witness.append(dict(row=int(i)+1,part=h+1,starts=samples[h][i].tolist(),
                            upper=int(envelope[h,i])))
    worst=np.partition(envelope.min(axis=0),4)[4]
    return dict(names=list(group),first=int(sum(bad[0])),second=int(sum(bad[1])),
                both=int(sum(bad.all(axis=0))),total=int(sum(union)),
                fifth=int(worst),witness=witness,
                digest=HASH(envelope.astype('<i8').tobytes()))


def audit(load, emit):
    samples=draws()
    prior=list(map(json.loads,load('resample309_01.jsonl',PRIOR).splitlines()))
    need(prior[-1]['event']=='PASS' and [r['number'] for r in prior[1:-1]]==list(range(150,310)),
         'prior audit')
    pins={r['number']:r['pin'] for r in prior[1:-1]}
    group={}
    mask=set()
    for n in (264,275,*range(310,320)):
        if n>309:
            reg=load(S3+f'views{n}_01.json')
            meta=json.loads(reg)
            start,*_,end=map(json.loads,load(S3+f'log{n}.jsonl').splitlines())
            need(start['event']=='START' and start['number']==n==meta['number']
                 and start['external']==meta and end['event']=='COMPLETE','log')
            need(meta['family']==('usd' if n<314 else 'metals' if n<318 else 'cbr'),'source')
            need(start['files']['PLAN.csv']==PLANS[S3] and
                 start['files'][f'views{n}_01.json']==HASH(reg),'manifest')
            ids={(n,t) for t in meta['previews']}
            need(len(ids)==len(meta['previews'])==(49 if n in (310,314,318) else 27),'previews')
            mask.update(ids)
            pins[n]=end['result']
        folder=S3 if n>=310 else 'S3/series06/' if n>=270 else 'S3/series05/'
        rows=json.loads(load(folder+f'out{n}.json',pins[n]))['candidates']
        need(set(rows)==set('ABC'),'candidate keys')
        for k in ('ABC' if n>309 else 'C'):
            r=rows[k]
            if n>309:
                need(r['extended_dsr']['N']==3710+3*(n-309)+len(mask),'extended count')
            checked=inspect(r,samples,minimum=True)
            data=r['controls']['K0']
            months=[]
            for h in ('h1','h2'):
                c=data['coverage'][h]
                path=c['series']
                need(all(z or not x for x,z in zip(path,c['affected'])),'nonzero omitted month')
                need(abs(fsum(path)-data['trading_delta_pp']['main'][h])<1e-10,'total')
                months.append(path)
            key=str(n)+k
            group[key]=months
            emit('CHECK',key=key,**checked)
    recent={key:g for key,g in group.items() if int(key[:-1])>=310}
    for scope,keys in [('usd',range(310,314)),('metals',range(314,318)),('cbr',range(318,320)),
                       ('recent',range(310,320)),('with_earlier',range(264,320))]:
        emit('LIMIT',scope=scope,**bounds({k:g for k,g in group.items() if int(k[:-1]) in keys},samples))
    need(len(recent)==30 and len(mask)==336,'size')
    emit('PASS',calls=0,previews=len(mask),count=3710+30+len(mask))


def run(ref, trial):
    need(re.fullmatch('[a-f0-9]{40}',ref) and re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'blocks319_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                   **fields),allow_nan=False,sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        pins={p:HASH((HERE/p).read_bytes()) for p in (Path(__file__).name,'audit_information.py',
                                                      'audit_resampling.py','audit_trend.py')}
        emit('START',ref=ref,code=pins,calls=0,scale=SCALE,slack=GAP)
        try:
            audit(inputs(ref,emit),emit)
        except BaseException as exc:
            emit('STOP',calls=0,reason=str(exc)[:240])
            raise


if __name__=='__main__':
    run(*sys.argv[1:])
