"""One controlled DEV run. Excludes 2148 and 2150. No final evaluation."""
import sys
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .contrast import HERE,SOURCE
from . import laws,verify_laws,verify_transfer,frontier
from ..fundamental_2133 import inputs,release
from ..waves_1634 import bank
from ..waves_884.experiment import evaluate_block,decide,record,compare
from ..waves_1134.runner import paired

OUT=HERE/'result'
NUM=(2144,2145,2146,2147,2149,2151,2152,2153)
ref=bank.ref
score=bank.score
digest=bank.io.values_hash


def manifest(files):
    lock={}
    for name in files:
        p=(HERE/name).resolve()
        ref.frozen(p)
        lock[name]=ref.digest(p)
    return lock


def intent():
    prior=SOURCE/'result/RECEIPT.json'
    receipt=bank.read(prior)
    assert receipt['completed'] and receipt['counter_after']==303761
    for name,value in receipt['outputs'].items():
        assert ref.digest(prior.parent/name)==value
    for name,value in bank.read(SOURCE/'result/INTENT.json')['code'].items():
        assert ref.digest((SOURCE/name).resolve())==value
    code=manifest(('GATES.md BOUNDS.md MECHANISM.md PRIOR.md RELEASE.md limits.csv capacity.csv floor.csv '
                   'laws.py verify_laws.py verify_transfer.py frontier.py verify_limits.py issue.py contrast.py '
                   '../fundamental_2133/release.py ../fundamental_2133/result/INTENT.json').split())
    cap=pd.read_csv(HERE/'capacity.csv')
    assert tuple(cap.groupby('num').can.min().loc[lambda t: t==1].index)==NUM
    assert len(cap)==60 and len(pd.read_csv(HERE/'limits.csv'))==540
    return dict(code=code,prior=ref.digest(prior),before=303761,numbers=NUM,
                excluded=[2148,2150],scope='DEV54')


def issue(job):
    key,data=job
    packs=[inputs.training(data,key,i) for i in (0,1)]
    tests=[data[key][i][:2] for i in (0,1)]
    a,beta=laws.transfer(packs[0],tests[0])
    alt,other=verify_transfer.predict(packs[1],tests[1])
    err=float(abs(beta-other).max())
    assert err<1.e-9 and np.isfinite(beta).all()
    maxerror=max(compare(a,alt,key))
    days=len(tests[0][0])
    assert days>=22 and a.shape==(3,days,17,3)
    p=[]
    q=[]
    for j,h in enumerate(laws.H):
        lower=frontier.box(packs[0],tests[0],h)
        pred=laws.predict(packs[0],tests[0],h)
        second=verify_laws.predict(packs[1],tests[1],h)
        eligible=[n-2147 for n in NUM[3:]]
        maxerror=max(maxerror,*compare(pred[eligible],second[eligible],key))
        for n in NUM[3:]:
            left,right=lower[n]
            assert ((left-1.e-13<=pred[n-2147])&(pred[n-2147]<=right+1.e-13)).all()
        # The unissued controls are not passed to any evaluation.
        p.append(np.concatenate([a[:,:,:,j],pred[eligible]]))
        q.append(np.concatenate([alt[:,:,:,j],second[eligible]]))
        mid=days//2
        for i,func in enumerate((laws.predict,verify_laws.predict)):
            prefix=tuple(t[:mid] for t in tests[i])
            poisoned=[t.copy() for t in tests[i]]
            poisoned[0][mid:]*=7
            poisoned[1][mid:,:,1:4]-=2
            check=(pred,second)[i][eligible,:mid]
            compare(func(packs[i],prefix,h)[eligible],check,'prefix')
            compare(func(packs[i],poisoned,h)[eligible,:mid],check,'future')
    cut=bank.schedule()[key+'_1']['cut']
    valid=packs[0][2]>0
    last=packs[0][3][valid].max()
    assert last<cut
    return key,p,q,beta,dict(max_pred=maxerror,max_coef=err,latest=str(last),cut=str(cut),pairs=int(valid.sum()))


def prepare():
    meta=intent()
    db,data=inputs.build()
    keys=[key for key in data if '2014' not in key]
    old=bank.read(SOURCE/'result/LOCK.json')
    existing=release.prior_hashes(11)
    first=bank.read(bank.source.OUT/'FORECAST_LOCK.json')
    for num in range(844,884):
        existing.add(tuple(first[k]['forecasts'][str(num)] for k in sorted(db)))
    for num in range(2134,2144):
        existing.add(tuple(old[k]['forecasts'][str(num)] for k in sorted(db)))
    assert len(existing)==1300
    lock,training,packets,params={},{},{},{}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key,p,q,beta,info in pool.map(issue,[(k,data) for k in keys]):
            training[key]=info
            for n,m in zip(NUM[:3],beta):
                params[f'{key}_{n}']=m
            for h,a,b in zip(laws.H,p,q):
                k=key+'_'+str(h)
                d=db[k]
                assert digest(d['y'])==old[k]['labels'] and digest(d['v'].astype('int64'))==old[k]['dates']
                lock[k]=dict(labels=old[k]['labels'],dates=old[k]['dates'],
                             forecasts={str(n):digest(m) for n,m in zip(NUM,a)})
                packets[k]=a,b
            print('locked',key,info['max_pred'],flush=True)
    assert set(lock)==set(db) and len(lock)==54
    for i,n in enumerate(NUM):
        chain=tuple(lock[k]['forecasts'][str(n)] for k in sorted(db))
        assert chain not in existing
        existing.add(chain)
        for q in range(1,5):
            for h in laws.H:
                np.testing.assert_array_equal(packets[f'full_2015Q{q}_{h}'][0][i],packets[f'T2019_2015Q{q}_{h}'][0][i])
    return meta,lock,training,params,packets,db


def execute(folder,pack):
    meta,lock,training,params,packets,db=pack
    old,personal=score.controls(bank.source.OLD)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    ref.store(folder/'TRAIN.json',training)
    ref.store(folder/'LOCK.json',lock)
    with (folder/'parameters.npz').open('xb') as f:
        np.savez_compressed(f,**params)
    assert bank.read(folder/'LOCK.json')==lock
    count=meta['before']
    ledger,tasks,diagnostics,stress,errors=[],[],[],[],[]
    rng=np.random.default_rng(NUM[0])
    try:
        with (folder/'EXPOSURE.jsonl').open('x') as stream:
            for k,(a,b) in packets.items():
                d=db[k]
                y,v=d['y'],d['v']
                seal=lock[k]
                assert digest(y)==seal['labels'] and digest(v.astype('int64'))==seal['dates']
                assert {str(n):digest(m) for n,m in zip(NUM,a)}==seal['forecasts']
                count+=len(NUM)
                record(stream,dict(key=k,count=count,**seal))
                book=dict(zip(bank.N,d['V']))
                book['B']=d['book']
                err=evaluate_block(book,y,v,a,b,old[k],personal.get(k),k,NUM[0],ledger,tasks,diagnostics)
                errors.append(err)
                if 'Q' not in k:
                    stress+=paired((book,y,v,a,None),k,NUM[0],rng)
        for rows in (ledger,tasks,diagnostics,stress):
            for row in rows:
                row['round']=NUM[row['round']-NUM[0]]
        decision=decide(ledger,diagnostics)
        tables=dict(ledger=ledger,decision=decision,diagnostics=diagnostics,tasks=tasks,stress=stress)
        assert [len(t) for t in tables.values()]==[432,48,48,816,96]
        for name,rows in tables.items():
            score.write(folder/(name+'.csv'),rows)
        ready=[n for n in NUM if sum(t['passed'] for t in decision if t['round']==n)==6]
        assert count==304193
        info=dict(completed=True,counter_before=meta['before'],counter_after=count,evaluated=len(ledger),
                  main=432,auxiliary=0,panels=0,final_admission=False,eligible=ready,distinct54=len(NUM),
                  passed=sum(t['passed'] for t in decision),max_metric=max(map(max,errors)),
                  max_pred=max(t['max_pred'] for t in training.values()),max_coef=max(t['max_coef'] for t in training.values()))
        ref.store(folder/'RECEIPT.json',dict(**info,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print(info,flush=True)
    except BaseException as e:
        ref.store(folder/'STOP.json',dict(counter=count,reason=repr(e)))
        raise


def replay(out,execute,pack):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'copy'
        execute(path,pack)
        def seal(folder):
            return {p.name:ref.digest(p) for p in folder.iterdir()}
        assert seal(path)==seal(out)
    print('PASS byte-exact replay',out.name)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--dev'],['--replay'],['--prepare'])
    if sys.argv[1]=='--dev':
        assert not OUT.exists()
        execute(OUT,prepare())
    elif sys.argv[1]=='--replay':
        replay(OUT,execute,prepare())
    else:
        prepare()
