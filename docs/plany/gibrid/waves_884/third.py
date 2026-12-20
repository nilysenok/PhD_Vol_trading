"""Frozen DEV adaptation. No full, validation test or OOS input."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from . import bars, model3, verify3, feedback
from .experiment import (HERE, source, score, ref, io, schedule, require,
                         compare,record,evaluate_block,decide)


def manifest():
    files='model3.py verify3.py feedback.py third.py test3.py SPEC3.md CARDS3.md ANALYSIS2.md PLAN.md BARS.md bars.py rawcheck.py experiment.py audit.py'.split()
    codes={}
    for k in files:
        p=HERE/k
        ref.frozen(p)
        codes[k]=ref.digest(p)
    path=HERE/'results2'/'RECEIPT.json'
    ref.frozen(path)
    r=json.loads(path.read_text())
    require(r['completed'] and r['counter_after']==237701,'PREVIOUS')
    for k,h in r['outputs'].items():
        require(ref.digest(path.parent/k)==h,k)
    return dict(before=237701,planned=2700,prior=ref.digest(path),code=codes,scope='DEV54_WITH_ARRIVALS')


def release(domain):
    packets={}
    locks={}
    for key,m in schedule().items():
        x,s,y,v=source.read(key,m,domain[0][key],*domain[1:])
        h=m['h']
        arrived=feedback.certified(bars.CACHE[m['tag']],s,h)
        z={**x,**arrived}
        a=model3.issue(z,s,h,[])
        b=verify3.issue(z,s,h,[])
        require(a.shape==(50,len(s),17),'OUTPUT')
        da,dr=compare(a,b,key)
        n=len(s)//2
        prefix={k:r[:n].copy() for k,r in z.items()}
        changed={k:r.copy() for k,r in z.items()}
        for name,value in changed.items():
            if name!='origin':
                value[n:]*=1.77 if name in ('XP','seen','H840') else .65
        for model,expected in [(model3,a),(verify3,b)]:
            compare(model.issue(prefix,s[:n],h,[]),expected[:,:n],'TIME_TRUNCATE')
            compare(model.issue(changed,s,h,[])[:,:n],expected[:,:n],'TIME_FUTURE')
        ready=arrived['origin']>=0
        first=np.flatnonzero(ready.any(1))
        require(len(first)>0 and first[0]>=h+1,'EMPTY/PREMATURE')
        np.testing.assert_allclose(a[:,:first[0]],np.broadcast_to(x['L_J'][:first[0]],a[:,:first[0]].shape),
                                   rtol=1e-14,atol=0)
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(i+984):io.values_hash(f) for i,f in enumerate(a)},
                        arrived=int(ready.sum()),first=int(first[0]),dates=len(s),abs=da,rel=dr)
        packets[key]=(x,y,v,a,b,s,arrived)
    return packets,locks


def align(packets):
    for key,(x,y,v,a,b,s,arrived) in packets.items():
        valid=(y>0)&(v<s[-1])
        i,j=np.where(arrived['origin']>=0)
        rows=arrived['origin'][i,j]
        flag=np.zeros_like(valid)
        flag[rows,j]=True
        np.testing.assert_array_equal(valid,flag,err_msg=key)
        require(((v[rows,j]<s[i])&(v[rows,j]>=s[i-1])&(rows<i)).all(),'LIVE_CLOCK')
        np.testing.assert_allclose(y[rows,j],arrived['seen'][i,j],rtol=1e-10,atol=1e-14)


def run(folder):
    meta=manifest()
    domain=source.preflight()[1:]
    ctrls,names=score.controls(source.OLD)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    ledger,tasks,diag,errors=[],[],[],[]
    try:
        bars.prepare(folder)
        packets,locks=release(domain)
        ref.store(folder/'LOCK.json',locks)
        require(json.loads((folder/'LOCK.json').read_text())==locks,'LOCK')
        print('LOCK',len(locks),flush=True)
        align(packets)
        count=meta['before']
        with (folder/'EXPOSURE.jsonl').open('x') as stream:
            for key,packet in packets.items():
                lock=locks[key]
                require(io.values_hash(packet[1])==lock['labels'] and
                        [io.values_hash(t) for t in packet[3]]==list(lock['forecasts'].values()),'CHANGED')
                count+=50
                record(stream,dict(key=key,count=count,**lock))
                errors.append(evaluate_block(*packet[:5],ctrls[key],names.get(key),key,984,ledger,tasks,diag))
        decision=decide(ledger,diag)
        require((len(ledger),len(tasks),len(diag),len(decision))==(2700,5100,300,300),'GRID')
        for k,r in [('ledger',ledger),('tasks',tasks),('diagnostics',diag),('decision',decision)]:
            score.write(folder/(k+'.csv'),r)
        unique=len({tuple(t['forecasts'][str(i)] for t in locks.values()) for i in range(984,1034)})
        winners=[i for i in range(984,1034) if sum(t['passed'] for t in decision if t['round']==i)==6]
        report=dict(completed=True,counter_before=meta['before'],counter_after=count,evaluated=len(ledger),
                    diagnostic=0,panels=0,final_admission=False,eligible=winners,distinct54=unique,
                    passed=sum(t['passed'] for t in decision),max_metric=max(map(max,errors)),
                    max_pred=max(max(t['abs'],t['rel']) for t in locks.values()))
        ref.store(folder/'RECEIPT.json',dict(**report,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print('DONE',report)
    except BaseException as exc:
        ref.store(folder/'STOP.json',dict(exception=repr(exc),completed_scores=len(ledger)))
        raise


if __name__=='__main__':
    dst=HERE/'results3'
    if sys.argv[1:]==['--dev']:
        run(dst)
    elif sys.argv[1:]==['--replay']:
        require((dst/'RECEIPT.json').exists(),'NO_RECEIPT')
        with tempfile.TemporaryDirectory() as tmp:
            other=Path(tmp)/'copy'
            run(other)
            def digests(p):
                return {v.name:ref.digest(v) for v in p.iterdir()}
            require(digests(dst)==digests(other),'EXACT')
            print('REPLAY OK')
    else:
        raise SystemExit('Specify --dev or --replay')
