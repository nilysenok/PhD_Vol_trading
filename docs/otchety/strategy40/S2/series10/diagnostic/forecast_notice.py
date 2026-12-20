"""Concentration of existing squared errors. No fit or fresh prices."""
import json
from pathlib import Path
from math import fsum,isclose
from collections import defaultdict
import numpy as np
from series10.access import LOG,TEMP,completed,append,sha
from k12dev import NAMES


def inspect(predictions,folds,truth,stats,lag):
    output={}
    for part in ('pre','post'):
        rows=[r for r in predictions if (r[0]<'2019')==(part=='pre')]
        if not rows:
            assert not stats.get(part)
            continue
        assert len(rows)==stats[part]['JQ']['n']
        byday=defaultdict(list)
        for r in rows:
            byday[r[0]].append(r)
        sums={}
        for i,col in enumerate(('base_mse','new_mse'),-2):
            sums[col]={day:fsum((r[i]-truth[r[0],r[1]])**2 for r in group) for day,group in byday.items()}
            assert isclose(fsum(sums[col].values())/len(rows),stats[part]['JQ'][col],rel_tol=1.e-12)
        def describe(row):
            day,symbol=row[:2]
            q,j=row[-2:]
            f=folds[day]
            c=f['columns'][str(lag)]
            return dict(day=day,symbol=symbol,abs_q=abs(q),abs_j=abs(j),abs_increment=abs(j-q),
                        train=f['rows'],days=f['dates'],observed=f['observed'][lag],columns=c,
                        day_share={k:v[day]/fsum(v.values()) if fsum(v.values()) else None for k,v in sums.items()})
        largest=max(byday,key=sums['new_mse'].get)
        output[part]=dict(largest_j=describe(max(rows,key=lambda r:abs(r[-1]))),
                         largest_error_day=describe(max(byday[largest],
                             key=lambda r:abs(r[-1]-truth[r[0],r[1]]))))
    return output


def sensitivities(rows):
    assert rows
    days={}
    for v in rows:
        day=v['day']
        note=(v['known'],v['source'],v['event'],v['events'],v['dates'])
        assert days.setdefault(day,note)==note
        assert bool(v['known'])==bool(v['source'])
        assert not v['event'] or v['known']
        assert v['events']<=v['dates']
    training=[e/d for k,s,y,e,d in days.values()]
    out=dict(count=len(rows),days=len(days),known=sum(v[0] for v in days.values()),
             events=sum(v[2] for v in days.values()),issues=len({v[1] for v in days.values()}-{0}),
             training=[min(training),float(np.median(training)),max(training)],
             max_error=max(v['error'] for v in rows))
    for k in ('X','Q','IX','JQ'):
        data=np.asarray([v[k] for v in rows])
        assert np.isfinite(data).all() and (data[:,0]<=data[:,1]+1.e-10).all()
        worst=rows[data[:,0].argmax()]
        out[k]=dict(quantiles=np.quantile(data,[.5,.95,1.],axis=0).tolist(),
                    maximum={j:worst[j] for j in ('day','name','train','dates','events','event','source')})
    return out


def main(n):
    assert n==429
    key=f'forecast{n}a'
    screen,run=f's{n}a',f'r{n}a'
    log=Path(__file__).parent/(key+'.jsonl')
    assert __debug__ and not log.exists()
    signed={}
    for role,attempt,files in [('screen',screen,['opportunities.npz','t.json','late.json','weights.json','folds.json','screen.json']),
                               ('run',run,['signals.npz'])]:
        rec,done=completed(LOG,n,role,attempt)
        for f in files:
            signed[attempt+'/'+f]=done['output'][f]
    append(log,key,'START',number=n,inputs=signed,code=sha(Path(__file__)),journal=sha(LOG),
           purpose='existing forecast errors and sensitivities, no models or new prices')
    try:
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        root=TEMP/screen
        with np.load(TEMP/run/'signals.npz') as data:
            dates=data['days'].astype('datetime64[D]')
        assert str(dates[0])=='2015-03-27' and str(dates[-1])=='2021-12-30'
        with np.load(root/'opportunities.npz') as data:
            book=data['T']
        truth={(str(dates[r['day']]),NAMES[r['j']]):10000.*int(r['gross'])/int(r['debit']) if r['q'] else 0.
               for r in book}
        assert len(truth)==len(book)
        stats=json.loads((root/'screen.json').read_text())['comparisons']
        folds={r['day']:r for r in json.loads((root/'folds.json').read_text())}
        result={}
        weights=json.loads((root/'weights.json').read_text())
        audit={}
        for lag,label in enumerate(('t','late')):
            pred=json.loads((root/(label+'.json')).read_text())
            old=weights[str(lag)]
            assert [(r['day'],r['name']) for r in old]==[(t[0],t[1]) for t in pred]
            for prefix in ('','deep_'):
                def keep(day):
                    return not prefix or all(m>=180 and d>=80 for m,d in folds[day]['observed'])
                select=[r for r in pred if keep(r[0])]
                ref={k:stats[label].get(prefix+k) for k in ('pre','post')}
                result[prefix+label]=inspect(select,folds,truth,ref,lag)
                audit[prefix+label]={}
                for part,r in result[prefix+label].items():
                    picked=[v for v in old if keep(v['day']) and (v['day']<'2019')==(part=='pre')]
                    assert len(picked)==ref[part]['X']['n']
                    h=sensitivities(picked)
                    audit[prefix+label][part]=h
                    print(label,prefix+part,h['events'],h['days'],h['training'],h['JQ'])
                    event=r['largest_error_day']
                    print(prefix+label,part,r['largest_j'],event['day'],event['day_share'])
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        append(log,key,'COMPLETE',result=result,audit=audit)
    except Exception as exc:
        append(log,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    import sys
    main(int(sys.argv[1]))
