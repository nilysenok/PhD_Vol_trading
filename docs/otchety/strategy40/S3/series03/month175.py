"""Remove one calendar month from a signed contrast, preserving the original decisions."""
import sys
import numpy as np
from read3 import load,table,a


def check(n):
    x = load(n,fields=['gross','fee'])
    dates = a.read_dates()
    months = dates.astype('datetime64[M]')
    rows = []
    for k in 'ABC':
        for name in ('K0','H'):
            value = (x[k]['gross']-x[k]['fee']-x[name]['gross']+x[name]['fee'])*100
            for h in ('h1','h2'):
                m = a.rubrics(dates)[h]
                best = {str(t):value[m&(months!=t)].sum() for t in np.unique(months[m])}
                t = min(best,key=best.get)
                rows.append([k,name,h,t,round(best[t],4),sum(v<=0 for v in best.values())])
    print(table(['Идея','Пара','Часть','Без месяца','Минимум','Неположительных'],rows))


if __name__=='__main__':
    check(int(sys.argv[1]))
