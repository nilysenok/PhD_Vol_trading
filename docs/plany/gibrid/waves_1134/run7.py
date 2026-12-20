"""Same evaluation as runner, with the entire seventh registration bound to the sixth."""
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from .runner import ref,io,source,issue,HERE,score,record,require,evaluate_block,paired,decide,manifest


def registration(w):
    require(w==7,'WAVE')
    meta=manifest(w)
    for name in 'third.py check_third.py run3.py test_third.py SPEC3.md CARDS3.md ANALYSIS2.md'.split():
        path=HERE/name
        ref.frozen(path)
        meta['code'][name]=ref.digest(path)
    for name in 'fourth.py check_fourth.py run4.py test_fourth.py SPEC4.md CARDS4.md ANALYSIS3.md ../waves_884/feedback.py'.split():
        path=(HERE/name).resolve()
        ref.frozen(path)
        meta['code'][name]=ref.digest(path)
    for name in 'fifth.py check_fifth.py run5.py test_fifth.py SPEC5.md CARDS5.md ANALYSIS4.md BOUND.md bound.py bounds.csv'.split():
        path=(HERE/name).resolve()
        ref.frozen(path)
        meta['code'][name]=ref.digest(path)
    for name in 'sixth.py check_sixth.py run6.py test_sixth.py SPEC6.md CARDS6.md ANALYSIS5.md MARKET.md sync.py test_sync.py SUPPORT.json ../waves_884/BARS.md ../waves_884/bars.py'.split():
        path=(HERE/name).resolve()
        ref.frozen(path)
        meta['code'][name]=ref.digest(path)
    prior=HERE/'results6'
    old=json.loads((prior/'INTENT.json').read_text())
    require(old['code']==meta['code'] and old['prior']==ref.digest(HERE/'results5/RECEIPT.json'),'CHAIN')
    for name in 'seventh.py check_seventh.py run7.py test_seventh.py SPEC7.md CARDS7.md ANALYSIS6.md HULL.md hull.py hull.csv SCREEN.md screen.py screen.csv LIMITS.md'.split():
        path=(HERE/name).resolve()
        ref.frozen(path)
        meta['code'][name]=ref.digest(path)
    return meta


def run(folder,w):
    meta=registration(w)
    first=1134+50*(w-1)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    ledger,tasks,diag,stress,errors=[],[],[],[],[]
    count=meta['before']
    try:
        from . import seventh
        packets,locks,details,entries=seventh.release()
        ref.store(folder/'TRAIN.json',details)
        ref.store(folder/'LOCK.json',locks)
        require(json.loads((folder/'LOCK.json').read_text())==locks,'LOCK')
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
    if len(sys.argv)!=3 or sys.argv[1] != '7' or sys.argv[2] not in ('--dev','--replay'):
        raise SystemExit('Specify 7 and --dev or --replay')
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
