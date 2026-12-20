"""Remove a maximal single-day contribution separately from each comparison."""
from read3 import load,table,a
import sys
import numpy as np


def audit(n):
    b = load(n,fields=['gross','fee'])
    ds = a.read_dates()
    rows = []
    for k,pair in zip('ABC','DEF'):
        for other in ['K0','K1','H',pair]:
            values = []
            for h in ('h1','h2'):
                m = a.rubrics(ds)[h]
                changes = ((b[k]['gross']-b[k]['fee'])-(b[other]['gross']-b[other]['fee']))[m]*100
                values.extend([str(ds[m][changes.argmax()]),round(changes.max(),3),
                               round(changes.sum()-changes.max(),3)])
            rows.append([k,other,*values])
    print(table(['Идея','Пара','День 1','Вклад','Остаток 1','День 2','Вклад','Остаток 2'],rows))


if __name__=='__main__':
    audit(int(sys.argv[1]))
