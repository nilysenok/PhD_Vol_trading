import json
import numpy as np
from s3audit import a,BASE,HERE,table


def load(n,fields):
    events = list(map(json.loads,(HERE/f'log{n}.jsonl').read_text().splitlines()))
    path = BASE/str(n)/events[0]['attempt']
    assert events[-1]['event']=='COMPLETE'
    books = {}
    for e in events:
        if e['event']!='PAIR_AGREES' or e['name'] in ('K0','K1'):
            continue
        key = e['name']
        src = path/(key+'.npz')
        assert a.digest(src)==e['output']
        with np.load(src) as z:
            books[key] = {k:z[k] for k in fields}
    return books


def assess():
    ds = a.read_dates()
    books = load(144,['main_events','main_fills','main_orders','main_P','fee','gross'])
    rows = []
    for key,u in books.items():
        anchor = books['A']
        for mask in ('h1','h2'):
            part = a.rubrics(ds)[mask]
            p = u['main_P'][-len(ds):][part]!=anchor['main_P'][-len(ds):][part]
            delta = 100*sum((u['gross']-u['fee']-anchor['gross']+anchor['fee'])[part])
            ev = u['main_events']
            start = len(ev)-len(ds)*9
            hits = np.where((ev[:,0]>0)&(np.r_[np.zeros(start,bool),part.repeat(9)])[:,None])
            orders = filled = 0
            for i,j in zip(*hits):
                b = ev[i,0,j]-2
                if b>=0:
                    assert u['main_orders'][i,b]==1
                    orders += 1
                    t = i+1+int(i%9!=8)
                    filled += int(t<len(ev) and u['main_fills'][t,b]>0)
            tail = ev[start:][part.repeat(9)]
            rows.append([key,mask,len(hits[0]),orders,filled,tail[:,1].sum(),tail[:,2].sum(),
             len(set(ds[part][p.any(1)].to_period('M'))),p.any(0).sum(),round(delta,4)])
    print(table(['Идея','Часть','Сигналов','Парных приказов','Покупок в срок','Второй выход',
                 'Отмен','К A месяцев','Имён','Разность к A'],rows))


if __name__=='__main__':
    assess()
