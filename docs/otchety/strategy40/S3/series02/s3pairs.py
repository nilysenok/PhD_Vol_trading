"""Signed paired comparisons, separating dividend, fee and exposure effects."""
import json
import sys
import numpy as np
from s3audit import a,BASE,HERE,table


def pairs(n,refs):
    log = (HERE/f'log{n}.jsonl').read_text()
    events = list(map(json.loads,log.splitlines()))
    path = BASE/str(n)/events[0]['attempt']
    a.require((path/'journal.jsonl').read_text()==log and events[-1]['event']=='COMPLETE','log')
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    books = {}
    for key in set(refs.split(',')+['K0','K1','A','B','C']):
        src = path/(key+'.npz')
        a.require(a.digest(src)==pins[key],key)
        with np.load(src) as z:
            books[key] = {k:z[k] for k in ('gross','fee','payout','main_P')}
    rows = []
    dates = a.read_dates()
    for key,ref in zip('ABC',refs.split(',')):
        for mask in ('h1','h2'):
            ix = a.rubrics(dates)[mask]
            def values(k):
                b = books[k]
                return np.array([100*(b['gross'][ix]-b['fee'][ix]).sum(),100*b['payout'][ix].sum(),
                    100*b['fee'][ix].sum(),b['main_P'][-len(ix):][ix].sum()/17])
            actual,base = values(key),values(ref)
            change = actual-base
            same = (actual[0]/actual[3]-base[0]/base[3])*min(actual[3],base[3]) if min(actual[3],base[3]) else None
            ex = [(actual-values(k))[:2] for k in ('K0','K1',ref)]
            rows.append([key,ref,mask,*[None if v is None else round(v,4) for v in
                          (*change[:3],same,*(v[0]-v[1] for v in ex))]])
    return table(['Идея','Пара','Часть','Чистая','Выплаты','Плата','Равная загрузка',
                  'Без выплат к К0','К К1','К паре'],rows)


if __name__=='__main__':
    print(pairs(int(sys.argv[1]),sys.argv[2]))
