"""Paired schedule sensitivity with signed state, orders and equity."""
from read3 import load,table,a
import numpy as np
import sys


def describe(n):
    scenarios = ('main','entry','exit','both')
    cols = ('P','C','G','rights','orders','fills','held')
    b = load(n,fields=['rights']+[t+'_'+k for t in scenarios for k in cols])
    rows = []
    dates = a.read_dates()
    for k in 'ABC':
        book = b[k]
        for s in scenarios:
            counts = []
            for field in ('rights','orders','fills','held'):
                def cells(t):
                    if field=='rights':
                        return book.get(t+'_rights',book['rights'])[::9]
                    return book[t+'_'+field]
                counts.append(int((cells(s)!=cells('main')).sum()))
            def net(z):
                return (z[s+'_G']-z[s+'_C'])[-len(dates):]
            sums = []
            for c in ('K0','K1'):
                for h in ('h1','h2'):
                    sums.append(round(float((net(book)-net(b[c]))[a.rubrics(dates)[h]].sum()*100/17),4))
            rows.append([k,s,*counts,*sums])
    print(table(['Идея','Сценарий','Права','Заявки','Исполнения','Владение',
                 'К0 1','К0 2','К1 1','К1 2'],rows))


if __name__=='__main__':
    describe(int(sys.argv[1]))
