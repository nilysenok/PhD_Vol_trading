"""Count every position exited before the minimum count of usable closes."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table
from matrix import observations


def counts():
    log = (HERE/'log136.jsonl').read_text()
    path = BASE/'136'/'01'
    events = list(map(json.loads,log.splitlines()))
    assert log==(path/'journal.jsonl').read_text() and events[-1]['event']=='COMPLETE'
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    valid = observations(a.read_dates())
    rows = []
    for k in ('K1','A','H','B','G','C','J'):
        src = path/(k+'.npz')
        a.require(a.digest(src)==pins[k],k)
        with np.load(src) as z:
            trades = z['trades']
            w = z['main_weight'] if k!='K1' else z['main_held'].astype(float)
            ages = np.array([valid[int(t):int(u),int(j)].sum() for j,t,u,*_ in trades])
            for threshold in ((18,27) if k=='K1' else (18,) if k in 'AH' else (27,)):
                sub = trades[ages<threshold]
                rows.append([k,threshold,len(trades),len(sub),int(sub[:,4].sum()),
                             round(sub[:,3].sum(),4),round(np.minimum(sub[:,3],0).sum(),4),
                             ((np.diff(w,axis=0,prepend=0)<0)&(w>0)).sum()])
    print(table(['Книга','Возраст','Входы','Раньше срока','Из них на краю','Итог ранних','Их минусы',
                 'Полупродаж всего'],rows))


if __name__=='__main__':
    counts()
