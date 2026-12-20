"""Frozen DEV adaptation. No full, validation test or OOS input."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from . import bars, model4, verify4, model5, verify5, third, feedback
from .experiment import (HERE, source, score, ref, io, schedule, require,
                         compare,record,evaluate_block,decide)


def manifest():
    files='model5.py verify5.py fifth.py test5.py SPEC5.md CARDS5.md ANALYSIS4.md model4.py verify4.py feedback.py third.py fourth.py test4.py SPEC4.md CARDS4.md ANALYSIS3.md SPEC3.md validate.py PLAN.md BARS.md bars.py rawcheck.py experiment.py audit.py'.split()
    codes={}
    for k in files:
        p=HERE/k
        ref.frozen(p)
        codes[k]=ref.digest(p)
    path=HERE/'results4'/'RECEIPT.json'
    ref.frozen(path)
    r=json.loads(path.read_text())
    require(r['completed'] and r['counter_after']==243101,'PREVIOUS')
    for k,h in r['outputs'].items():
        require(ref.digest(path.parent/k)==h,k)
    return dict(before=243101,planned=2700,prior=ref.digest(path),code=codes,scope='DEV54_RELEASED_COMPONENTS')


def predict(z,model,previous):
    issued=previous.issue(z)
    return model.issue({**z,'A':issued[7],'B':issued[15]}),issued


def release(domain,synthetic=False):
    prior=json.loads((HERE/'results4/LOCK.json').read_text())

    raw={}
    for key,m in schedule().items():
        x,s,y,v=source.read(key,m,domain[0][key],*domain[1:])
        arr=feedback.certified(bars.CACHE[m['tag']],s,m['h'])
        raw[key]=(x,y,v,s,arr)
    packets,locks={},{}
    for prefix in sorted({k.rsplit('_',1)[0] for k in raw}):
        keys=[prefix+'_'+str(h) for h in (1,5,22)]
        group=[raw[k] for k in keys]
        s=group[0][3]
        require(all(np.array_equal(item[3],s) for item in group),'ISSUE_CLOCK')
        z={k:np.stack([item[i][k] for item in group])
           for k,i in [('L_J',0),('XP',0),('R',0),('H840',0),('V838',0),('seen',4),('origin',4)]}
        complete=(z['origin']>=0).all(0)
        require(complete.any(),'NO_TRIPLES')
        a,base=predict(z,model5,model4)
        b,refbase=predict(z,verify5,verify4)
        for g,key in enumerate(keys):
            for ix,num in [(7,'1041'),(15,'1049')]:
                compare(base[ix,g],refbase[ix,g],num)
                if not synthetic:
                    require(io.values_hash(base[ix,g])==prior[key]['forecasts'][num],'ANCESTOR')

        require(a.shape==(50,3,len(s),17),'OUTPUT')
        n=len(s)//2
        short={k:v[:,:n].copy() for k,v in z.items()}
        changed={k:v.copy() for k,v in z.items()}
        for k,r in changed.items():
            if k!='origin':
                r[:,n:]*=.52 if k=='XP' else 1.63
        for model,prev,expected in [(model5,model4,a),(verify5,verify4,b)]:
            compare(predict(short,model,prev)[0],expected[:,:,:n],'TIME_TRUNCATE')
            compare(predict(changed,model,prev)[0][:,:,:n],expected[:,:,:n],'TIME_FUTURE')
        start=np.flatnonzero((z['origin']>=0).any((0,2)))[0]
        for g,key in enumerate(keys):
            x,y,v,s,arr=raw[key]
            da,dr=compare(a[:,g],b[:,g],key)
            ready=arr['origin']>=0
            first=np.flatnonzero(ready.any(1))[0]
            require(first==schedule()[key]['h']+1,'FIRST_FEEDBACK')
            for i,(left,right) in enumerate([(x['L_J'],x['H840']),(base[7,g],x['H840']),
                                         (base[7,g],x['XP']),(base[7,g],x['V838']),(base[7,g],base[15,g])]):
                cold=np.sqrt(left[:start]*right[:start])
                np.testing.assert_allclose(a[10*i:10*i+10,g,:start],np.broadcast_to(cold,(10,start,17)),
                                           rtol=1e-13,atol=0)
            locks[key]=dict(labels=io.values_hash(y),forecasts={str(i+1084):io.values_hash(f)
                            for i,f in enumerate(a[:,g])},arrived=int(ready.sum()),first=int(first),
                            triples=int(complete.sum()),dates=len(s),abs=da,rel=dr)
            packets[key]=(x,y,v,a[:,g],b[:,g],s,arr)
    return packets,locks


def align(packets):
    third.align(packets)
    shared={}
    for key,(x,y,v,a,b,s,arr) in packets.items():
        seen=shared.setdefault(key.rsplit('_',1)[0],np.full(y.shape,np.datetime64('NaT','D')))
        i,j=np.where(arr['origin']>=0)
        obs=v[arr['origin'][i,j],j]
        require(((seen[i,j]==obs)|np.isnat(seen[i,j])).all(),'DIFFERENT_TARGET_DATE')
        seen[i,j]=obs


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
                errors.append(evaluate_block(*packet[:5],ctrls[key],names.get(key),key,1084,ledger,tasks,diag))
        decision=decide(ledger,diag)
        require((len(ledger),len(tasks),len(diag),len(decision))==(2700,5100,300,300),'GRID')
        for k,r in [('ledger',ledger),('tasks',tasks),('diagnostics',diag),('decision',decision)]:
            score.write(folder/(k+'.csv'),r)
        unique=len({tuple(t['forecasts'][str(i)] for t in locks.values()) for i in range(1084,1134)})
        winners=[i for i in range(1084,1134) if sum(t['passed'] for t in decision if t['round']==i)==6]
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
    dst=HERE/'results5'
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
