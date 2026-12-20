"""Matched issuer and opening comparison with arbitrary references for the three books."""
from read3 import load,table
import sys
import numpy as np


def difference(n,refs):
    x = load(n,fields=['trades','gross','fee','ranking'])
    rows = []
    for key,ref in zip('ABC',refs.split(','),strict=True):
        records = []
        for book in (key,ref):
            b = x[book]
            amounts = {(ticker,t):net for ticker,t,end,net,edge in b['trades']}
            assert len(amounts)==len(b['trades'])
            assert abs(sum(amounts.values())-100*(b['gross']-b['fee']).sum())<1.e-8
            records.append(amounts)
        l,r = records
        plus = sum(v for j,v in l.items() if j not in r)
        minus = sum(v for j,v in r.items() if j not in l)
        shared = sum(v-r[j] for j,v in l.items() if j in r)
        assert abs(plus-minus+shared-(sum(l.values())-sum(r.values())))<1.e-8
        events = x[key]['ranking'][1:]
        joint = int((events&x[ref]['ranking'][1:]).sum())
        successive = int((events&x[ref]['ranking'][1:]&x[ref]['ranking'][:-1]).sum())
        rows.append([key,ref,len(l.keys()-r.keys()),len(r.keys()-l.keys()),round(plus-minus,4),
                     round(shared,4),int(events.sum()),joint,successive])
    print(table(['Идея','Пара','Новые','Пропущенные','Вклад замен','Общие входы',
                 'События после первой даты','Совпадают с парой','У пары также вчера'],rows))


if __name__=='__main__':
    difference(int(sys.argv[1]),sys.argv[2])
