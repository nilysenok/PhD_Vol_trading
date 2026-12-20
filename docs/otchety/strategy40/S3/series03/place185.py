"""Observed slots and exposure-normalized contrasts for the four required comparisons."""
import numpy as np
from read3 import load,table,a
import sys


def describe(n):
    x = load(n,fields=['main_P','main_held','gross','fee'])
    ds = a.read_dates()
    rows = []
    for key,pair in zip('ABC','DEF'):
        for other in ['K0','K1','H',pair]:
            for h in ('h1','h2'):
                m = a.rubrics(ds)[h]
                def metrics(k):
                    b = x[k]
                    used = b['main_held'][-9*len(m):][m.repeat(9)].sum(1)
                    money = 100*(b['gross']-b['fee'])[m].sum()
                    deployed = b['main_P'][-len(m):][m].sum()/17
                    return used.mean(),money,deployed
                u,v,w = metrics(key)
                y,z,t = metrics(other)
                delta = (v/w-z/t)*min(w,t) if min(w,t)>0 else None
                rows.append([key,other,h,*[round(f,4) if f is not None else '—' for f in (u,y,v-z,delta)]])
    print(table(['Идея','Пара','Часть','Среднее число имён по H1','У пары','Результат',
                 'При равной загрузке'],rows))


if __name__=='__main__':
    describe(int(sys.argv[1]))
