"""Completed repetitions following the first exit obligation on a held position."""
from read4 import load,table,a
import numpy as np
import sys


def cycles(x,proposal):
    state = x['state']
    fills = x['main_fills']
    rows = []
    for j in range(17):
        changes = np.flatnonzero(fills[:,j])
        np.testing.assert_array_equal(fills[changes,j],(-1)**np.arange(len(changes)))
        for k in range(1,len(changes),2):
            start,end = changes[k-1:k+1]
            off = np.flatnonzero(~state[start:end,j])
            lost = np.flatnonzero(~proposal[start:end+1,j])
            assert len(off) or len(lost)
            handover = len(lost)>0 and (not len(off) or lost[0]<=off[0])
            next_trade = k+1<len(changes)
            rows.append((end//9,j,1 if handover else 2,next_trade,k+2<len(changes),
                         next_trade and changes[k+1]//9==end//9))
    return rows


def show(n):
    x=load(n,fields=['state','main_fills','rights','main_reasons','main_orders'])
    dates=a.read_dates()
    rows=[]
    for k in 'HABCDEF':
        b=x[k]
        offset=len(b['rights'])//9-len(dates)
        trades=cycles(b,x['H']['rights'])
        for h in ('h1','h2'):
            mask=a.rubrics(dates)[h]
            for reason in (1,2):
                block=[r for r in trades if mask[r[0]-offset] and r[2]==reason]
                seen=[r for r in block if r[4]]
                rows.append([k,h,'H' if reason==1 else 'k',len(block),sum(r[3] for r in block),
                    sum(r[5] for r in block),len(seen),
                    len(set(dates[r[0]-offset].astype('datetime64[M]') for r in seen)),
                    len(set(r[1] for r in seen)),sum(r[3] and not r[4] for r in block)])
    print(table(['Книга','Часть','Причина','Продаж','Повтор','В тот же день',
                 'Полных','Месяцы','Имён','Открыто на краю'],rows))


if __name__=='__main__':
    show(int(sys.argv[1]))
