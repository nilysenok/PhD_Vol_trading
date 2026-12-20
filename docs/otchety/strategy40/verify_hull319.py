"""Independent check of five certificates. Reconstruct only the indicated rows.
No optimizer, no trading inputs, all monetary comparisons use exact decimals."""
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
RECEIPT='fb10897c06af5dc944ba800db3983e2e61ec82170f777cc6305c09357c4780a4'


def check(ok,key):
    if not ok:
        raise ValueError(key)


def shares(cert,samples,occupied):
    # Each row has an independent draw per half. Expand the sampled months first.
    months=[0]*84
    used=set()
    for t,h,mass in cert['terms']:
        check(all(type(x) is int for x in (t,h,mass)) and 1<=t<=10000 and
              h in (1,2) and mass>0 and (t-1)%20==cert['group'],'identity')
        n=48 if h==1 else 36
        offset=0 if h==1 else 48
        for start in samples[h-1][t-1]:
            for j in range(3):
                months[offset+(int(start)+j)%n]+=mass
        used.add(t)
    check(used and not occupied.intersection(used),'overlapping pairs')
    check(sum(v for _,_,v in cert['terms'])==cert['total'],'masses')
    occupied.update(used)
    return months


def charge(values,coeff):
    check(len(values)==84==len(coeff) and all(t>=0 for t in coeff),'months')
    # Both the serialized decimal and its binary64 representation are checked.
    total=0
    exact=Fraction()
    for t,v in zip(coeff,values):
        if t:
            dec=Fraction(v)
            binary=Fraction(float(v))
            check(abs(dec-binary)<Fraction(1,10**11),'serialization')
            total+=t*(5-((-binary.numerator*10**9)//binary.denominator))
            exact+=t*max(dec,binary)
    check(exact<=Fraction(total,10**9),'outward bound')
    return total,exact


def verify(emit):
    path=HERE/'hull319_01.jsonl'
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==RECEIPT,'certificate file')
    records=list(map(json.loads,raw.splitlines()))
    check(records[0]['event']=='START' and records[-1]['event']=='PASS' and
          records[0]['groups']==20 and records[0]['scale']==10**9 and
          records[0]['slack']==5 and records[-1]['proven']==5,'scope')
    pins=[(r['file'],r['sha']) for r in records if r['event']=='PIN' and r['file'].startswith('S3/')]
    certs=[r for r in records if r['event']=='CERTIFICATE']
    check(len(pins)==250 and len(certs)==len({r['group'] for r in certs})==5,'size')
    gen=np.random.default_rng(131)
    draws=[gen.integers(0,n,(10000,n//3),dtype='int64') for n in (48,36)]
    seen=set()
    weights=[shares(c,draws,seen) for c in certs]
    results=[[] for c in certs]
    for n,(name,pin) in enumerate(pins,70):
        s=(n-70)//40+1
        check(name==('S3/' if s==1 else f'S3/series{s:02}/')+f'out{n}.json','order')
        data=subprocess.check_output(['git','show',records[0]['ref']+':./'+name],cwd=HERE)
        check(sha256(data).hexdigest()==pin and data==(HERE/name).read_bytes(),name)
        obj=json.loads(data,parse_float=Fraction)['candidates']
        check(set(obj)==set('ABC'),'candidate')
        for rec in obj.values():
            path=rec['controls']['K0']['coverage']
            x=path['h1']['series']+path['h2']['series']
            for j,w in enumerate(weights):
                results[j].append(charge(x,w))
    for c,w,col in zip(certs,weights,results):
        bound=max(x for x,y in col)
        remainder=max(y for x,y in col)
        check(len(col)==750 and bound==c['maximum']<0 and remainder<0,'proof')
        emit('VERIFIED',group=c['group'],terms=len(c['terms']),checks=len(col),
             maximum=bound,month_mass=sum(w),max_exact=str(remainder),
             upper_per_month=str(Fraction(bound,sum(w)*10**9)))
    return len(seen)


def run(trial):
    check(re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'proof319_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=sha256(Path(__file__).read_bytes()).hexdigest(),receipt=RECEIPT)
        try:
            n=verify(emit)
            emit('PASS',distinct_draws=n,checks=3750)
        except BaseException as exc:
            emit('STOP',message=str(exc)[:240])
            raise


if __name__=='__main__':
    run(sys.argv[1])
