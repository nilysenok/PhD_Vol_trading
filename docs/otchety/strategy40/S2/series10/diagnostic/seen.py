"""Count support for already described errors. No new forecasts, outcomes or filters."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from series10.access import LOG,TEMP,completed,append,sha
from k12dev import NAMES

ROOT=Path(__file__).parent


def state(n,x,z):
    if not x[-1]:
        return ()
    def sign(v):
        return int(np.sign(round(float(v),10)))
    v=sign(x[{424:9,425:13,426:11}[n]])
    return (v,*map(sign,z[4:] if n==424 else z))


def describe(n,screen,run):
    with np.load(run/'signals.npz') as data:
        days=list(map(str,data['days'].astype('datetime64[D]')))
    assert days[0]=='2015-03-27' and days[-1]=='2021-12-30'
    with np.load(screen/'opportunities.npz') as data:
        x,z,book=data['x'],data['z'],data['X']
    if n==426:
        book=book[book['hit_day']>0]
    keys=[(int(r['day'])+(int(r['hit_day']) if n==426 else 0),NAMES[r['j']]) for r in book]
    assert len(set(keys))==len(keys)==x.shape[1]==z.shape[1]
    ends=defaultdict(int)
    for (d,s),r in zip(keys,book):
        t=int(r['day'])+max(0,int(r['sell'])//54)
        ends[d]=max(t,ends[d])
    ref=ROOT/f'forecast{n}a.jsonl'
    previous=json.loads(ref.read_text().splitlines()[-1])
    assert previous['state']=='COMPLETE'
    fold={d['day']:d for d in json.loads((screen/'folds.json').read_text())}
    result={}
    for lag,name in enumerate(('t','late')):
        groups=[state(n,v,u) for v,u in zip(x[lag],z[lag])]
        observed=set(d for (d,_),v in zip(keys,groups) if v)
        sample=set(d for d,_ in keys if fold[days[d]]['used'])
        result[name]=info=dict(observed_days=len(observed),observed_rows=sum(map(bool,groups)),
             used_days=len(sample),used_rows=sum(d in sample for d,s in keys),
             predicted_observed_days=len(sample&observed),
             predicted_observed_rows=sum(bool(v) and d in sample for (d,_),v in zip(keys,groups)))
        examples=[]
        for prefix in ('','deep_'):
            for part,row in previous['result'][prefix+name].items():
                for lab,test in row.items():
                    index=keys.index((days.index(test['day']),test['symbol']))
                    d,s=keys[index]
                    train=[i for i,(t,_) in enumerate(keys) if ends[t]<d]
                    assert len(train)==test['train']
                    old=[i for i in train if groups[i]]
                    def counts(seq):
                        return [int(len(seq)),len(set(keys[i][0] for i in seq))]
                    assert counts(old)==test['observed']
                    event=groups[index]
                    same=[i for i in old if groups[i]==event] if event else []
                    examples.append(dict(sample=prefix+part,kind=lab,day=days[d],symbol=s,state=event,
                                   same=counts(same) if event else None,
                                   same_name=counts([i for i in same if keys[i][1]==s]) if event else None))
        info['examples']=examples
    return result


def main():
    key='seen426a'
    log=ROOT/(key+'.jsonl')
    assert __debug__ and not log.exists()
    signed={}
    for n in (424,425,426):
        for role,attempt,files in [('screen',f's{n}a',['opportunities.npz','folds.json']),
                                   ('run',f'r{n}a',['signals.npz'])]:
            rec,done=completed(LOG,n,role,attempt)
            for f in files:
                signed[TEMP/attempt/f]=done['output'][f]
        path=ROOT/f'forecast{n}a.jsonl'
        signed[path]=sha(path)
    append(log,key,'START',code=sha(Path(__file__)),journal=sha(LOG),
           inputs={f.parent.name+'/'+f.name:h for f,h in signed.items()},
           purpose='support counts only at published extrema, no new decisions')
    try:
        assert all(sha(f)==h for f,h in signed.items())
        data={n:describe(n,TEMP/f's{n}a',TEMP/f'r{n}a') for n in (424,425,426)}
        assert all(sha(f)==h for f,h in signed.items())
        append(log,key,'COMPLETE',result=data)
        for n,r in data.items():
            for lag,v in r.items():
                print(n,lag,{k:a for k,a in v.items() if k!='examples'},v['examples'][:2])
    except Exception as exc:
        append(log,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    main()
