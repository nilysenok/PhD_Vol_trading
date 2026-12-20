"""Concentration of existing squared errors. No fit or fresh prices."""
import json
from pathlib import Path
from math import fsum,isclose
from collections import defaultdict
import numpy as np
from series10.access import LOG,TEMP,completed,append,sha
from k12dev import NAMES


from .forecast_notice import inspect,sensitivities


def main(n):
    assert n==434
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
           utility=sha(Path(__file__).with_name('forecast_notice.py')),
           purpose='existing forecast errors and sensitivities, no models or new prices')
    try:
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        root=TEMP/screen
        with np.load(TEMP/run/'signals.npz') as data:
            dates=data['days'].astype('datetime64[D]')
        assert str(dates[0])=='2015-03-27' and str(dates[-1])=='2021-12-30'
        with np.load(root/'opportunities.npz') as data:
            book=data['T']
        book=book[(book['q']>0)&(book['nday']<0)]
        truth={(str(dates[r['day']+4]),NAMES[r['j']]):float(r['screen_value']) for r in book}
        assert len(truth)==len(book)
        stats=json.loads((root/'screen.json').read_text())['comparisons']
        folds={r['day']:r for r in json.loads((root/'folds.json').read_text())}
        def purity(items):
            assert all(not set(r['blocked']).intersection(s) for r in items for s in r['train_sources'])
            cleaned=[r for r in items if r['purged']]
            return dict(observed_queries=len(items),removed_dates=sum(r['purged'] for r in items),
                       cleaned=len(cleaned),max_purge=max([r['purged'] for r in items]+[0]),
                       unique_excluded=len({v for r in cleaned for v in r['blocked']}))
        purge={key:purity([r for r in folds.values() if key=='all' or r['used']]) for key in ('all','used')}
        print(purge)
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
                    seen=[len(folds[r['day']]['train_sources'][lag]) for r in picked if r['known']]
                    h['previous_issues']=[min(seen),max(seen)] if seen else None
                    h['event_issues']=len({r['source'] for r in picked if r['event']})
                    assert all(r['source'] in folds[r['day']]['blocked'] for r in picked if r['known'])
                    audit[prefix+label][part]=h
                    print('announcements',h['event_issues'],'range',h['previous_issues'])
                    print(label,prefix+part,h['events'],h['days'],h['known'],h['issues'],
                          h['training'],h['max_error'],h['JQ']['quantiles'][-1],h['JQ']['maximum'])
                    event=r['largest_error_day']
                    print(prefix+label,part,r['largest_j'],event['day'],event['day_share'])
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        append(log,key,'COMPLETE',result=result,audit=audit,purge=purge)
    except Exception as exc:
        append(log,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    import sys
    main(int(sys.argv[1]))
