"""Simultaneous positions by execution timestamp and the effect versus the common delay."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def joint():
    lines = (HERE/'log124.jsonl').read_text().splitlines()
    pins = {v['name']:v['output'] for v in map(json.loads,lines) if v['event']=='PAIR_AGREES'}
    def read(key):
        path = BASE/'124/01'/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            return x['main_held'][-1765*9:],x['main_P'][-1765:],100*(x['gross']-x['fee'])
    rows = []
    _,base,ref = read('F')
    dates = a.read_dates()
    for key in ('K1','F','H','A','B','C'):
        held,exposure,money = read(key)
        count = held.sum(1)
        raw,adjust = [],[]
        for h in ('h1','h2'):
            m = a.rubrics(dates)[h]
            x,y = exposure[m].sum(),base[m].sum()
            raw.append((money[m]-ref[m]).sum())
            adjust.append(min(x,y)*(money[m].sum()/x-ref[m].sum()/y))
        rows.append([key,int((count==0).sum()),int((count>=2).sum()),int((count==3).sum()),
                     *[' / '.join(f'{v:+.3f}' for v in vals) for vals in (raw,adjust)]])
    return table(['Идея','Без позиции','Хотя бы две','Три','К F','К F при равной загрузке'],rows)


if __name__=='__main__':
    print(joint())
