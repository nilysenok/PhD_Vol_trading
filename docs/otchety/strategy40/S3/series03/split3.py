"""Reconcile signed ledger differences by actual carry, intraday, payout and fees."""
import numpy as np
from read3 import load,table,a
import sys


def split(n,refs='D,E,F'):
    names = ['night','intra','payout','fee']
    b = load(n,fields=names+['gross'])
    dates = a.read_dates()
    rows = []
    for key,other in zip('ABC',refs.split(',')):
        for ref in dict.fromkeys(('K0','K1','H',other)):
            for h in ('h1','h2'):
                m = a.rubrics(dates)[h]
                def change(k):
                    return (b[key][k]-b[ref][k])[m].sum()*100
                night,intra,cash,cost = map(change,names)
                clean = night+intra-cost
                assert abs(clean+cash-change('gross')+cost)<1.e-8
                rows.append([key,ref,h,*[round(x,4) for x in (night,intra,cash,cost,clean,clean+cash)]])
    print(table(['Идея','Пара','Часть','Перенос','Внутри дня','Выплаты','Плата',
                 'Чистая без выплат','Чистая'],rows))


if __name__=='__main__':
    split(int(sys.argv[1]),*sys.argv[2:])
