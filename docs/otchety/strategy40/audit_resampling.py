"""Reproduce the two-part bootstrap from saved S3 development results without assuming a verdict."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_trend import HERE, need, saved, signed, source_folder


def draws():
    rng = np.random.Generator(np.random.PCG64(131))
    return [rng.integers(n,size=(10000,n//3)) for n in (48,36)]


def resample(values,affected,starts):
    a = np.asarray(values,dtype=float)
    m = np.asarray(affected)
    n = len(a)
    need(a.shape==m.shape==(n,) and m.dtype.kind=='b' and np.isfinite(a).all(),'months')
    need(starts.shape==(10000,n//3) and starts.min()>=0 and starts.max()<n,'block starts')
    # Cache the sum and size of each possible circular block before sampling.
    def totals(x):
        windows = x+np.roll(x,-1)+np.roll(x,-2)
        return windows[starts].sum(axis=1)
    sums = totals(np.where(m,a,0.))
    counts = totals(m.astype(np.int64))
    return np.divide(sums,counts,out=np.full(len(sums),-np.inf),where=counts>0)


def inspect(record,starts,minimum=False):
    parts = record['controls']['K0']['coverage']
    limits = []
    for label,draw in zip(('h1','h2'),starts):
        c = parts[label]
        need(len(c['series'])==draw.shape[1]*3 and c['months']==sum(c['affected']),'month coverage')
        limits.append(resample(c['series'],c['affected'],draw))
    worst = np.minimum(*limits)
    report = record['bootstrap']
    zeros = int((worst<=0).sum())
    need(report['empty']==np.isneginf(worst).sum() and zeros==report['nonpositive'],'counts')
    deviations = []
    indices = (1,2,3,5,167) if minimum else (2,3,5,167)
    if minimum:
        need('q1' in report,'missing first statistic')
    for n in indices:
        value = float(np.partition(worst,n-1)[n-1])
        stated = report['q'+str(n)]
        if value==-np.inf:
            need(stated is None,'empty sample')
            continue
        need(stated is not None and abs(value-stated)<1e-10 and (value>0)==(stated>0),'quantile')
        deviations.append(abs(value-stated))
    passed = zeros<5
    need(passed==('K0_bootstrap' not in record['fail']),'bootstrap decision')
    need(record['passes_numeric'] is (not record['fail'] and not record['insufficient']),'numeric')
    return dict(nonpositive=zeros,passed=passed,maximum=max(deviations,default=0.),
                coverage=not record['insufficient'],numeric=record['passes_numeric'])


def run(last,target):
    need(150<=last<=229 and re.fullmatch('resample'+str(last)+'_[0-9]{2}[.]jsonl',target),'scope')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',last=last,code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
             (Path(__file__).name,'audit_trend.py')})
        try:
            starts = draws()
            for n in range(150,last+1):
                folder,candidates,_,_,_ = saved(n)
                pin = sha256((folder/'result.json').read_bytes()).hexdigest()
                record = json.loads(signed(source_folder(n)/f'out{n}.json',pin))
                need(candidates==record['candidates'],'source drift')
                emit('VERIFIED',number=n,pin=pin,
                     values={k:inspect(candidates[k],starts,minimum=n>=190) for k in 'ABC'})
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:160])
            raise


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
