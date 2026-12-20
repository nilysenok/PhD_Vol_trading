"""Frozen DEV54, record each opening before computing loss. No final-panel code path."""
from pathlib import Path
import tempfile
import json
import sys
import numpy as np
from ..waves_884.experiment import ref,source,io,score,record,require,evaluate_block,decide,NAMES
from ..waves_884.stress import bounds
from . import issue

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'waves_884/results5'
PRIOR='6631a60ce11384f26afbffa686d8cce78332935177b69b4a5089a9a99488f444'
COMMON='input.py runner.py issue.py physical.py verify.py verify_fit.py test.py CORE.md ESTIMATE.md PLAN.md CARDS.md REVIEW.md'.split()
COMMON+=['../waves_884/'+k+'.py' for k in ('experiment','stress','validate')]
COMMON+=['../series_844_883/'+k+'.py' for k in ('run','score','verify')]


def manifest(w):
    previous=OLD if w==1 else HERE/f'results{w-1}'
    receipt=previous/'RECEIPT.json'
    ref.frozen(receipt)
    old=json.loads(receipt.read_text())
    require(old['completed'] and old['counter_after']==245801+(w-1)*2700,'BEFORE')
    if w==1:
        require(ref.digest(receipt)==PRIOR,'1133')
    for k,v in old['outputs'].items():
        require(ref.digest(previous/k)==v,k)
    hashes={}
    more=['stop1_names/'+k for k in ('LOCK.json','TRAIN.json','EXPOSURE.jsonl','INTENT.json','STOP.json')] if w==1 else ['next.py','check_next.py','test_next.py','SPEC2.md','CARDS2.md','ANALYSIS1.md']
    for name in COMMON+more:
        path=(HERE/name).resolve()
        ref.frozen(path)
        hashes[name]=ref.digest(path)
    return dict(code=hashes,prior=ref.digest(receipt),before=old['counter_after'],scope='DEV54',wave=w)


def paired(pkt,key,first,rng):
    x,y,v,a,b=pkt
    ok=y>0
    dates,rev=np.unique(v[ok],return_inverse=True)
    wt=(ok/(ok.sum(0)*17))[ok]
    mat=[]
    out=[]
    for base in ('L_J','XP'):
        original=x[base]
        r=y[ok]/original[ok]
        z=np.log(a[:,ok]/original[ok])
        diff=wt*(z+r*np.expm1(-z))
        day=np.stack([np.bincount(rev.ravel(),weights=d) for d in diff])
        names=np.stack([np.bincount(np.where(ok)[1],weights=d) for d in diff])
        np.testing.assert_allclose(names.sum(1),day.sum(1),atol=2e-13,rtol=0.)
        mat.append(day)
        tag,year,h=key.split('_')
        for i,(dd,nn) in enumerate(zip(day,names)):
            jj=np.argsort(dd)
            kk=np.argsort(nn)
            out.append(dict(round=first+i,branch=tag,block=year,h=int(h),base=base,
                            delta=dd.sum(),rest5=dd[jj[5:]].sum(),rest3_names=nn[kk[3:]].sum(),
                            n=len(dd),days=int((dd<0).sum()),names=int((nn<0).sum()),
                            best5=' '.join(map(str,dates[jj[:5]])),best3=' '.join(NAMES[j] for j in kk[:3]),
                            worst5=' '.join(map(str,dates[jj[-5:]])),worst3=' '.join(NAMES[j] for j in kk[-3:])))
    for length in (5,22,44):
        stats=bounds(np.concatenate(mat).T,length,rng)
        for k,r in stats.items():
            name='max100' if k=='max500' else k
            for entry,num in zip(out,r):
                entry[name+'_'+str(length)]=num
    return out


def run(folder,w):
    meta=manifest(w)
    first=1134+50*(w-1)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    ledger,tasks,diag,stress,errors=[],[],[],[],[]
    count=meta['before']
    try:
        if w==1:
            packets,locks,details,entries=issue.release()
        else:
            from . import next as follow
            packets,locks,details,entries=follow.release()
        ref.store(folder/'TRAIN.json',details)
        ref.store(folder/'LOCK.json',locks)
        require(json.loads((folder/'LOCK.json').read_text())==locks,'LOCK')
        if w==1:
            stop=HERE/'stop1_names'
            for name in ['LOCK.json','TRAIN.json']:
                require((stop/name).read_bytes()==(folder/name).read_bytes(),'RETRY_CHANGED_'+name)
            records=[json.loads(line) for line in (stop/'EXPOSURE.jsonl').read_text().splitlines()]
            require(len(records)==28,'RETRY_COUNT')
            for idx,r in enumerate(records,1):
                key=r.pop('key')
                require(key==list(packets)[idx-1] and r.pop('count')==meta['before']+50*idx
                        and r==locks[key],'RETRY_EXPOSURE')
            print('REPRODUCED PRIOR LOCK AND 1400 SCORES INPUTS',flush=True)
        for key,args in entries.items():
            issue.alignment(*args)
        print('LOCK',len(locks),flush=True)
        ctrls,names=score.controls(source.OLD)
        rng=np.random.default_rng(first)
        with (folder/'EXPOSURE.jsonl').open('x') as stream:
            for key,packet in packets.items():
                lock=locks[key]
                require(io.values_hash(packet[1])==lock['labels'] and
                        [io.values_hash(a) for a in packet[3]]==list(lock['forecasts'].values()),'MUTATION')
                count+=50
                record(stream,dict(key=key,count=count,**lock))
                errors.append(evaluate_block(*packet,ctrls[key],names.get(key),key,first,ledger,tasks,diag))
                if 'Q' not in key:
                    stress.extend(paired(packet,key,first,rng))
        decision=decide(ledger,diag)
        require(tuple(map(len,[ledger,tasks,diag,decision,stress]))==(2700,5100,300,300,600),'GRID')
        for k,r in [('ledger',ledger),('tasks',tasks),('diagnostics',diag),('decision',decision),('stress',stress)]:
            score.write(folder/(k+'.csv'),r)
        unique=len({tuple(t['forecasts'][str(i)] for t in locks.values()) for i in range(first,first+50)})
        ready=[i for i in range(first,first+50) if sum(t['passed'] for t in decision if t['round']==i)==6]
        report=dict(completed=True,counter_before=meta['before'],counter_after=count,evaluated=len(ledger),
                    diagnostic=0,panels=0,final_admission=False,eligible=ready,distinct54=unique,
                    passed=sum(t['passed'] for t in decision),max_metric=max(map(max,errors)),
                    max_pred=max(max(t['abs'],t['rel']) for t in locks.values()))
        ref.store(folder/'RECEIPT.json',dict(**report,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print('DONE',report)
    except BaseException as exc:
        ref.store(folder/'STOP.json',dict(exception=repr(exc),completed_scores=len(ledger),counter=count))
        raise


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('1','2') or sys.argv[2] not in ('--dev','--replay'):
        raise SystemExit('Specify 1 or 2 and --dev or --replay')
    wave=int(sys.argv[1])
    dst=HERE/f'results{wave}'
    if sys.argv[2]=='--dev':
        run(dst,wave)
    else:
        require((dst/'RECEIPT.json').exists(),'NO_RECEIPT')
        with tempfile.TemporaryDirectory() as tmp:
            duplicate=Path(tmp)/'copy'
            run(duplicate,wave)
            def digests(p):
                return {v.name:ref.digest(v) for v in p.iterdir()}
            require(digests(dst)==digests(duplicate),'EXACT')
            print('REPLAY OK')
