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
    key=f'linear{n}a'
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
           purpose='existing linear errors and sensitivities, no models or new prices')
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
        weights=json.loads((root/'weights.json').read_text())
        folds={r['day']:r for r in json.loads((root/'folds.json').read_text())}
        result={}
        for lag,label in enumerate(('t','late')):
            pred=json.loads((root/(label+'.json')).read_text())
            rows=[(d,name,x,i) for d,name,x,r,i,q,j in pred]
            old=weights[str(lag)]
            assert [(r['day'],r['name']) for r in old]==[(t[0],t[1]) for t in pred]
            reference={p:{'JQ':stats[label][p]['IX']} for p in ('pre','post')}
            detail=inspect(rows,folds,truth,reference,lag)
            result[label]={}
            for p,item in detail.items():
                observations=[v for v in old if (v['day']<'2019')==(p=='pre')]
                h=sensitivities(observations)
                saved=result[label][p]=dict(IX=h['IX'])
                for key,info in item.items():
                    info['abs_i']=info.pop('abs_j')
                    info['abs_x']=info.pop('abs_q')
                    match,=[r for r in observations if (r['day'],r['name'])==(info['day'],info['symbol'])]
                    info['weights']=match['IX']
                    info['source']=match['source']
                    info['prior_issues']=len(folds[info['day']]['train_sources'][lag])
                    saved[key.replace('largest_j','largest_i')]=info
                print(label,p,saved['largest_i'],saved['largest_error_day']['day'],
                      saved['largest_error_day']['day_share'],h['IX']['quantiles'][-1])
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        append(log,key,'COMPLETE',result=result)
    except Exception as exc:
        append(log,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    import sys
    main(int(sys.argv[1]))
