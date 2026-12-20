"""Chronological ten-rule batches with one exposure journal per 50 and a strict replay."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile,sys,os
import numpy as np
import pandas as pd
from .bank import HERE,OLD,N,ROOT,ref,io,read,restore,score,source
from . import issue
from ..waves_884.experiment import evaluate_block,decide,record
from ..waves_1134.runner import paired


def intent(w,cards):
    previous=ROOT if w==1 else HERE/f'results{w-1}/RECEIPT.json'
    ref.frozen(previous)
    receipt=read(previous)
    expected=272801+(w-1)*2700
    assert receipt['completed'] and receipt['counter_after']==expected
    for name,value in receipt['outputs'].items():
        assert ref.digest(previous.parent/name)==value
    files='GATES.md METHOD.md SEAL.json bank.py mathq.py independent.py first.py second.py card.py screen.py run.py issue.py'.split()
    files+=[f'CARDS{w}.md',f'cards{w}.csv']
    files+=['../waves_1134/runner.py','../waves_884/experiment.py','../waves_884/stress.py',
            '../series_844_883/score.py','../series_844_883/verify.py']
    for group in sorted({c[1] for c in cards}):
        files+=[f'BOUND{group}.md',f'bounds{group}.csv',f'ceiling{group}.csv']
        if group!=1:
            files+=[f'wave{group}.py',f'verify{group}.py']
        y=pd.read_csv(HERE/f'ceiling{group}.csv')
        for n,g,j,f in cards:
            if g==group:
                part=y[y.id==f*25+j]
                assert len(part)==6 and part.can.min()==1
    if w!=1:
        files+=[f'REVIEW{w-1}.md']
    code={}
    for name in files:
        p=(HERE/name).resolve()
        ref.frozen(p)
        code[name]=ref.digest(p)
    return dict(code=code,prior=ref.digest(previous),wave=w,before=expected)


def prior_hashes(w):
    seen=set()
    for folder,count in [(OLD.parent/'waves_884',5),(OLD,10),(HERE,w-1)]:
        for i in range(1,count+1):
            t=read(folder/f'results{i}/LOCK.json')
            for n in next(iter(t.values()))['forecasts']:
                seen.add(tuple(t[k]['forecasts'][n] for k in sorted(t)))
    return seen


def check10(first,rows,diag,groups):
    l=pd.DataFrame(rows)
    d=pd.DataFrame(diag)
    g=pd.DataFrame(groups)
    assert len(l)==540 and len(g)==len(d)==60
    q=l.block.str.contains('Q')
    parent=pd.read_csv(OLD/'results3/ledger.csv',float_precision='round_trip')
    ref22=pd.read_csv(OLD/'results7/ledger.csv',float_precision='round_trip')
    k=['branch','block','h']
    r=pd.concat([parent[(parent['round']==1281)&(parent.h!=22)],ref22[(ref22['round']==1445)&(ref22.h==22)]])
    cmp=l.merge(r[k+['loss']].rename(columns={'loss':'base'}),on=k,validate='many_to_one')
    year=cmp[~cmp.block.str.contains('Q')]
    wins=(year.loss<year.base-1e-12).groupby([year['round'],year.h]).min()
    info=[]
    for h in (1,5,22):
        a=l[(l.h==h)&q]
        b=g[g.h==h]
        count=int(wins.loc[:,h].sum())
        info.append(dict(h=h,first=first,better_both=count,quarters=int(b.quarters.sum()),
                         possible=int(b.total.sum()),breadth_min=int(b.groupby('round').breadth.min().max()),
                         mean_loss=float(a.loss.mean()),miss=float(a.gap.clip(lower=0).mean()),
                         worst=float(a.gap.max()),passed=int(b.passed.sum()),
                         decision='retain_for_analysis' if count else 'no_stable_gain'))
    return info


def execute(folder,w):
    cards=pd.read_csv(HERE/f'cards{w}.csv').values.tolist()
    start=1634+(w-1)*50
    assert [v[0] for v in cards]==list(range(start,start+50))
    meta=intent(w,cards)
    db=restore(Path(os.environ['GIBRID_CACHE']))
    prices,names=score.controls(source.OLD)
    seen=prior_hashes(w)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    count=meta['before']
    ledger,tasks,diag,errors,decisions,review=[],[],[],[],[],[]
    locks={k:dict(labels=io.values_hash(x['y']),forecasts={}) for k,x in db.items()}
    train={k:{} for k in db}
    annual={}
    try:
        with ProcessPoolExecutor(5,initializer=issue.init,initargs=(os.environ['GIBRID_CACHE'],)) as pool, \
                (folder/'EXPOSURE.jsonl').open('x') as stream:
            for batch in range(5):
                first=start+batch*10
                subset=cards[batch*10:batch*10+10]
                results=list(pool.map(issue.predict,subset))
                seal={}
                for n,res in zip(range(first,first+10),results):
                    vector=tuple(io.values_hash(res[k][0]) for k in sorted(db))
                    if vector in seen:
                        raise ValueError(('DUPLICATE',n))
                    seen.add(vector)
                    for key,value in zip(sorted(db),vector):
                        train[key][str(n)]=res[key][2]
                        locks[key]['forecasts'][str(n)]=value
                        seal.setdefault(key,{})[str(n)]=value
                ref.store(folder/f'LOCK{batch+1}.json',seal)
                assert read(folder/f'LOCK{batch+1}.json')==seal
                for key,x in db.items():
                    a,b=[np.stack([r[key][i] for r in results]) for i in (0,1)]
                    assert [io.values_hash(p) for p in a]==list(seal[key].values())
                    assert io.values_hash(x['y'])==locks[key]['labels']
                    book=dict(zip(N,x['V']))
                    book['B']=x['book']
                    pkt=book,x['y'],x['v'],a,b
                    count+=10
                    record(stream,dict(key=key,count=count,labels=locks[key]['labels'],forecasts=seal[key]))
                    errors.append(evaluate_block(*pkt,prices[key],names.get(key),key,first,ledger,tasks,diag))
                    if 'Q' not in key:
                        annual.setdefault(key,[]).append(a)
                step=decide(ledger[-540:],diag[-60:])
                decisions.extend(step)
                stage=check10(first,ledger[-540:],diag[-60:],step)
                review.extend(stage)
                ref.store(folder/f'REVIEW{batch+1}.json',stage)
                print('REVIEW',first,[i['better_both'] for i in stage],sum(i['passed'] for i in stage),flush=True)
                if any(sum(r['passed'] for r in step if r['round']==n)==6 for n in range(first,first+10)):
                    print('Candidate requires separate admission review',flush=True)
        ref.store(folder/'LOCK.json',locks)
        ref.store(folder/'TRAIN.json',train)
        stress=[]
        rng=np.random.default_rng(start)
        for k,arrays in annual.items():
            x=db[k]
            stress+=paired((dict(zip(N,x['V'])),x['y'],x['v'],np.concatenate(arrays),None),k,start,rng)
        assert tuple(map(len,[ledger,tasks,diag,decisions,stress,review]))==(2700,5100,300,300,600,15)
        for name,rows in [('ledger',ledger),('tasks',tasks),('diagnostics',diag),('decision',decisions),
                          ('stress',stress),('progress',review)]:
            score.write(folder/(name+'.csv'),rows)
        ready=[n for n in range(start,start+50) if sum(r['passed'] for r in decisions if r['round']==n)==6]
        result=dict(completed=True,counter_before=meta['before'],counter_after=count,evaluated=len(ledger),
                    diagnostic=0,panels=0,final_admission=False,eligible=ready,distinct54=50,
                    passed=sum(t['passed'] for t in decisions),max_metric=max(map(max,errors)),
                    max_pred=max(max(t['delta'],t['relative']) for row in train.values() for t in row.values()),
                    max_coef=max(t['error'] for row in train.values() for t in row.values()))
        ref.store(folder/'RECEIPT.json',dict(**result,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print('DONE',result)
    except BaseException as exc:
        ref.store(folder/'STOP.json',dict(exception=repr(exc),completed_scores=len(ledger),counter=count))
        raise


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3 or sys.argv[2] not in ('--dev','--replay'):
        raise SystemExit('wave --dev or --replay')
    wave=int(sys.argv[1])
    path=HERE/f'results{wave}'
    if sys.argv[2]=='--dev':
        execute(path,wave)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            dup=Path(tmp)/'copy'
            execute(dup,wave)
            def digests(p):
                return {v.name:ref.digest(v) for v in p.iterdir()}
            assert digests(dup)==digests(path)
            print('REPLAY OK')
