"""Numerical audit of existing predictions only. No target, training, or trade runs."""
from pathlib import Path
import json
import numpy as np
from series10.access import LOG,FOLDER,TEMP,completed,append,sha
from k12dev import NAMES

OUT=Path(__file__).parent
KEYS=['shock','scale','slot','log_buy_goal','log_mark_goal','log_mark_buy','log_index','index_missing']


def normalize(x,y):
    mask=np.ptp(x,axis=0)>0
    a,b=x[:,mask],y[:,mask]
    mu,s=a.mean(0),a.std(0)
    return (a-mu)/s,(b-mu)/s,mask


def exam(x,y):
    a,b,kept=normalize(x,y)
    labels=np.array(KEYS)[kept].tolist()
    u,v=np.triu_indices(len(labels))
    names=labels+[labels[i]+'*'+labels[j] for i,j in zip(u,v)]
    def full(q):
        return np.column_stack((q,q[:,u]*q[:,v]))
    z=full(a)
    w=full(b)
    c,e,mask=normalize(z,w)
    h=int(np.argmax(np.abs(e).max(axis=0)))
    k=int(np.flatnonzero(mask)[h])
    return dict(raw_count=[len(np.unique(x[:,i])) for i in range(x.shape[1])],
                max_x=float(np.max(abs(a))),max_future_x=float(np.max(abs(b))),
                max_q=float(np.max(abs(c))),max_future_q=float(np.max(abs(e))),
                feature=names[k],train_count=len(x),test_count=len(y),
                prior_different=len(np.unique(z[:,k])),prior_range=float(np.ptp(z[:,k])),
                prior_sd=float(np.std(z[:,k])),prior_abs_max=float(np.max(abs(z[:,k]))),
                repeated_15=len(np.unique(z[:,k].round(15))),repeated_12=len(np.unique(z[:,k].round(12))),
                raw_equal=[[KEYS[i],KEYS[j]] for i in range(8) for j in range(i)
                           if np.array_equal(x[:,i],x[:,j])],
                product_different={name:len(np.unique(z[:,j])) for j,name in enumerate(names)
                                   if mask[j] and np.ptp(z[:,j])<1e-12})


def check():
    root=TEMP/'s422a'
    with np.load(root/'opportunities.npz') as data:
        assert np.array_equal(data['x'][0],data['x'][1])
        x=data['x'][0]
        book=data['T']
    days=np.load(TEMP/'r422a'/'signals.npz')['days'].astype('datetime64[D]')
    assert len(days)==1709 and str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30'
    book=book[(book['q']>0)&(book['sell']//54>1)]
    assert len(book)==len(x)==517
    keys=sorted(range(len(book)),key=lambda i:(book[i]['day'],NAMES[int(book[i]['j'])]))
    labels=[(str(days[book[i]['day']+1]),NAMES[int(book[i]['j'])]) for i in keys]
    dates=book['day'][keys]+1
    settled=book['day'][keys]+book['sell'][keys]//54
    ends={d:max(settled[dates==d]) for d in set(dates)}
    records={}
    scored=[]
    for d in sorted(ends):
        old=[idx for idx,t in enumerate(dates) if ends[t]<d]
        if not old:
            continue
        scored.extend(lbl for lbl,t in zip(labels,dates) if t==d)
        records[str(days[d])]=exam(x[np.array(keys)[old]],x[np.array(keys)[dates==d]])
    predictions={}
    for lag in ('t','late'):
        forecasts=json.loads((root/(lag+'.json')).read_text())
        assert [tuple(r[:2]) for r in forecasts]==scored
        predictions[lag]={}
        for idx,key in enumerate('XRIQJ',2):
            r=max(forecasts,key=lambda a:abs(a[idx]))
            predictions[lag][key]=dict(date=r[0],name=r[1],absolute=abs(r[idx]))
    worst=max(records,key=lambda k:records[k]['max_future_q'])
    return dict(max_day=worst,maximum=records[worst],forecasts=predictions,
                max_train_x=max(r['max_x'] for r in records.values()),
                max_train_q=max(r['max_q'] for r in records.values()),dates=len(records),
                n=len(scored),affected=[k for k,r in records.items() if r['product_different']])


def main():
    name='diagnose422a'
    dest=OUT/(name+'.jsonl')
    assert __debug__ and not dest.exists()
    signed={}
    for role,attempt,files in [('screen','s422a',['opportunities.npz','t.json','late.json']),
                               ('run','r422a',['signals.npz'])]:
        rec,done=completed(LOG,422,role,attempt)
        for key in files:
            signed[attempt+'/'+key]=done['output'][key]
    code=sha(Path(__file__))
    append(dest,name,'START',number=422,code=code,inputs=signed,journal=sha(LOG),
           purpose='inspect existing X and Q scales only, no fitting')
    try:
        assert all(sha(TEMP/k)==v for k,v in signed.items())
        data=check()
        assert sha(Path(__file__))==code and all(sha(TEMP/k)==v for k,v in signed.items())
        append(dest,name,'COMPLETE',**data)
        print(data)
    except Exception as e:
        append(dest,name,'ERROR',reason=repr(e))
        raise


if __name__=='__main__':
    main()
