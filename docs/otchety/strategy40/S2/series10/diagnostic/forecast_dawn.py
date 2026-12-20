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
    assert n==432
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
            book=data['F']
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
                    print(label,prefix+part,h['events'],h['days'],h['known'],h['issues'],
                          h['training'],h['max_error'],h['JQ']['quantiles'][-1],h['JQ']['maximum'])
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
