"""One ten-rule DEV release with 22 simultaneous horizons on 18 sealed blocks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile,sys
import numpy as np
import pandas as pd
from . import inputs,joint,extend,verify_fit,verify_extend
from .inputs import HERE,bank,ANCHORS
from ..waves_1634.run import prior_hashes
from ..waves_884.experiment import compare,evaluate_block,record,decide
from ..waves_1134.runner import paired
from ..series_844_883 import verify

OUT=HERE/'result'
PREV=HERE.parent/'waves_1634/results10/RECEIPT.json'
FIRST=2134
HASH=bank.io.values_hash
ref=bank.ref
score=bank.score


def intent():
    rc=bank.read(PREV)
    assert rc['completed'] and rc['counter_after']==299801
    assert ref.digest(PREV)=='9f476d28e1fbc212fdf8250d24a1195967cd8d7e955cd7f6f46ee91aef3f3e33'
    for k,v in rc['outputs'].items():
        assert ref.digest(PREV.parent/k)==v
    files='GATES.md DESIGN.md EXTENSION.md BOUNDS.md RELEASE.md limits.csv capacity.csv limits1.csv capacity1.csv'.split()
    files+='inputs.py limits.py extend.py joint.py verify_fit.py verify_path.py verify_features.py verify_extend.py release.py'.split()
    files+=['../waves_1634/'+i for i in ('DUE.json','SEAL.json','bank.py','settlement.py','run.py','screen.py')]
    files+=['../waves_884/'+i for i in ('bars.py','rawcheck.py','experiment.py','stress.py')]
    files+=['../waves_1134/runner.py','../series_844_883/score.py','../series_844_883/verify.py']
    code={}
    for name in files:
        p=(HERE/name).resolve()
        ref.frozen(p)
        code[name]=ref.digest(p)
    assert pd.read_csv(HERE/'capacity.csv').can.min()==0
    table=pd.read_csv(HERE/'capacity1.csv')
    assert len(table)==12 and table.can.min()==1
    return dict(code=code,prior=ref.digest(PREV),stage=1,before=299801)


def paths(train,test,side):
    b,x,y,v=train
    base,current=test
    model,mod=(joint,extend) if side==0 else (verify_fit,verify_extend)
    r=(y/b[...,None]).reshape(-1,22)
    preds=[]
    coef=[]
    for arm in range(5):
        w=model.weights(y,v,arm).reshape(-1,22)
        for info in (0,1):
            X=mod.extend(b,x,1,info).reshape(-1,47+2*info)
            beta=model.fit(X,r,w,arm)
            forecast=mod.extend(base,current,1,info)
            if side==0:
                log=np.einsum('tij,hj->tih',forecast,beta)
            else:
                log=np.dot(forecast,beta.T)
            out=base[...,None]*np.exp(log)
            assert out.shape==(*base.shape,22) and np.isfinite(out).all() and (out>0).all()
            preds.append(out)
            coef.append(beta)
    return np.stack(preds),coef


def issue(job):
    key,data=job
    packs=[inputs.training(data,key,i) for i in range(2)]
    parts=[paths(packs[i],data[key][i][:2],i) for i in range(2)]
    (a,c),(b,d)=parts
    pred=max(compare(a,b,key))
    param=max(float(np.max(abs(t-u))) for t,u in zip(c,d))
    assert param<1e-9 and all(np.isfinite(t).all() for t in c)
    assert len(c)==len(a)==10
    return key,a,b,dict(max_pred=pred,max_coef=param,
        n_train=int((packs[0][2]>0).sum()),latest=str(packs[0][3][packs[0][2]>0].max())),c


def truth(key,h,data,db):
    k=f'{key}_{h}'
    if h in ANCHORS:
        return db[k]['y'],db[k]['v']
    _,_,y,v=data[key][0]
    day=v[:,:,h-1]
    return np.where(np.isnat(day),np.nan,y[:,:,h-1]),day


def prepare():
    meta=intent()
    db,data=inputs.build()
    keys=[k for k in data if '2014' not in k]
    assert len(keys)==18
    seen=prior_hashes(11)
    old=bank.read(bank.source.OUT/'FORECAST_LOCK.json')
    for n in range(844,884):
        seen.add(tuple(old[k]['forecasts'][str(n)] for k in sorted(old)))
    assert len(seen)==1290
    packets,fit,lock,params={},{},{},{}
    with ThreadPoolExecutor(4) as pool:
        for key,a,b,info,coef in pool.map(issue,[(k,data) for k in keys]):
            packets[key]=a,b
            fit[key]=info
            for i,c in enumerate(coef):
                params[f'{key}_{FIRST+i}']=c
            for h in range(1,23):
                y,v=truth(key,h,data,db)
                lock[f'{key}_{h}']=dict(labels=HASH(y),dates=HASH(v.astype('int64')),
                    forecasts={str(FIRST+i):HASH(f[:,:,h-1]) for i,f in enumerate(a)})
            print('locked',key,info['max_coef'],info['max_pred'],flush=True)
    for i in range(10):
        row=tuple(lock[k]['forecasts'][str(FIRST+i)] for k in sorted(db))
        assert row not in seen
        seen.add(row)
    for q in range(1,5):
        for a,b in zip(packets[f'full_2015Q{q}'],packets[f'T2019_2015Q{q}']):
            np.testing.assert_array_equal(a,b)
    return meta,db,data,packets,fit,lock,params


def execute(folder,pack):
    meta,db,data,packets,fit,lock,params=pack
    old,personal=score.controls(bank.source.OLD)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',meta)
    ref.store(folder/'TRAIN.json',fit)
    with (folder/'parameters.npz').open('xb') as f:
        np.savez_compressed(f,**params)
    ref.store(folder/'LOCK.json',lock)
    assert bank.read(folder/'LOCK.json')==lock and len(lock)==396
    count=meta['before']
    ledger,tasks,diag,errors,trail,stress=[],[],[],[],[],[]
    rng=np.random.default_rng(FIRST)
    try:
        with (folder/'EXPOSURE.jsonl').open('x') as stream:
            for key,(a,b) in packets.items():
                tag,period=key.split('_')
                for h in range(1,23):
                    k=key+'_'+str(h)
                    y,v=truth(key,h,data,db)
                    f=a[:,:,:,h-1]
                    other=b[:,:,:,h-1]
                    seal=lock[k]
                    assert HASH(y)==seal['labels'] and HASH(v.astype('int64'))==seal['dates']
                    assert [HASH(p) for p in f]==list(seal['forecasts'].values())
                    count+=10
                    record(stream,dict(key=k,count=count,**seal))
                    results=[score.metrics(y,p)[1] for p in f]
                    errors.append(score.differences(
                        np.array([[t[m] for m in score.METRICS] for t in results]),verify.metrics(other,y)))
                    trail.extend(dict(round=FIRST+i,branch=tag,block=period,h=h,**t) for i,t in enumerate(results))
                    if h in ANCHORS:
                        x=db[k]
                        book=dict(zip(bank.N,x['V']))
                        book['B']=x['book']
                        errors.append(evaluate_block(book,y,v,f,other,old[k],personal.get(k),k,FIRST,ledger,tasks,diag))
                        if 'Q' not in period:
                            stress+=paired((book,y,v,f,None),k,FIRST,rng)
        decisions=decide(ledger,diag)
        sets=dict(ledger=ledger,decision=decisions,diagnostics=diag,tasks=tasks,stress=stress,trail=trail)
        assert [len(v) for v in sets.values()]==[540,60,60,1020,120,3960]
        for name,rows in sets.items():
            score.write(folder/(name+'.csv'),rows)
        ready=[n for n in range(FIRST,FIRST+10) if sum(r['passed'] for r in decisions if r['round']==n)==6]
        assert count==303761
        info=dict(completed=True,counter_before=meta['before'],counter_after=count,evaluated=len(trail),
                  main=540,auxiliary=3420,panels=0,final_admission=False,eligible=ready,distinct54=10,
                  passed=sum(t['passed'] for t in decisions),max_metric=max(map(max,errors)),
                  max_pred=max(t['max_pred'] for t in fit.values()),max_coef=max(t['max_coef'] for t in fit.values()))
        ref.store(folder/'RECEIPT.json',dict(**info,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print(info,flush=True)
    except BaseException as e:
        ref.store(folder/'STOP.json',dict(counter=count,reason=repr(e)))
        raise


def compare_folder(dup):
    def digests(p):
        return {v.name:ref.digest(v) for v in p.iterdir()}
    assert digests(dup)==digests(OUT)
    print('PASS byte-exact replay of ten DEV trajectories')


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--dev'],['--replay'],['--prepare'])
    if sys.argv[1]=='--dev':
        assert not OUT.exists()
        execute(OUT,prepare())
    elif sys.argv[1]=='--replay':
        with tempfile.TemporaryDirectory() as tmp:
            dup=Path(tmp)/'copy'
            execute(dup,prepare())
            compare_folder(dup)
    else:
        prepare()
