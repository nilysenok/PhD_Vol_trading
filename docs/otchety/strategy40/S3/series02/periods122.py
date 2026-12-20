"""Leave out the worst case among non-overlapping correction clusters."""
from s3audit import a,BASE,HERE,table
import json
import numpy as np


def periods():
    logs = list(map(json.loads,(HERE/'log122.jsonl').read_text().splitlines()))
    path = BASE/'122/01'
    pins = {v['name']:v['output'] for v in logs if v['event']=='PAIR_AGREES'}
    def read(key):
        p = path/(key+'.npz')
        a.require(a.digest(p)==pins[key],key)
        with np.load(p) as x:
            return a.PP*(x['main_G']-x['main_C'])[-1765:],x['regime'],x['dip']
    dates = a.read_dates()
    ref,sign,weak = read('K0')
    periods = []
    for day in np.flatnonzero(weak):
        if not periods or day>=periods[-1][1]:
            periods.append([day,min(len(dates),day+6)])
        else:
            periods[-1][1] = min(len(dates),day+6)
    rows = []
    for key in 'ABC':
        delta = read(key)[0]-ref
        best,l,r = max((delta[l:r].sum(),l,r) for l,r in periods)
        rows.append([key,*[round(delta[sign==n].sum(),3) for n in (-1,0,1)],len(periods),
                     f'{dates[l]} — {dates[r-1]}',round(delta.sum()-best,3)])
    return table(['Идея','Спад','Смешанно','Рост','Участков','Лучший участок','Без него'],rows)


if __name__=='__main__':
    print(periods())
