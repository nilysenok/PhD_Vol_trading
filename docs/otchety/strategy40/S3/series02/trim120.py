"""Sensitivity to the three largest positive issuer-day differences."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def trim(n):
    events = [json.loads(v) for v in (HERE/f'log{n}.jsonl').read_text().splitlines()]
    folder = BASE/str(n)/events[0]['attempt']
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    dates = a.read_dates()
    def read(key):
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            return a.PP*(x['main_G']-x['main_C'])[-len(dates):]
    rows = []
    for key in 'ABC':
        delta = read(key)-read('K0')
        largest = np.argsort(-delta.ravel(),kind='stable')[:3]
        ii,jj = np.unravel_index(largest,delta.shape)
        extra = ', '.join(f'{dates[i]} {a.TICKERS[j]} {delta[i,j]:+.2f}' for i,j in zip(ii,jj) if delta[i,j]>0)
        rows.append([key,extra,round(delta.sum()-np.maximum(delta[ii,jj],0).sum(),3)])
    return table(['Идея','Лучшие изменения к К0','Остаток'],rows)


if __name__=='__main__':
    print(trim(120))
