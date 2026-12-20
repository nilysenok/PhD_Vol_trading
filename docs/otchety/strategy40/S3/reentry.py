"""Executions, edges and unmatched purchases in a 131 state episode."""
import numpy as np
from diagnose import a, BASE, HALVES
import sys


def report(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    with np.load(folder/'K1.npz') as z:
        state = z['state']
        index = (state&~np.vstack((np.zeros((1,17),bool),state[:-1]))).cumsum(0)
    if n==82:
        with np.load(folder/'K2.npz') as z:
            once = z['gross']-z['fee']
    print('| Вариант | Покупки | Не исполнено | Продажи | На краю | Повтор в эпизоде | Из них закрыто | X2 − K2 по частям |')
    print('|---|---|---|---|---|---|---|---|')
    for key in ('K1','A','B','C'):
        with np.load(folder/(key+'.npz')) as z:
            fills = z['main_fills']
            seen = set()
            count = done = 0
            for j,start,stop,net,edge in z['trades']:
                event = (j,index[int(start),int(j)])
                if event in seen:
                    count += 1
                    done += 1-int(edge)
                seen.add(event)
            closed = int((fills<0).sum())
            bought = int((fills>0).sum())
            lost = int((z['main_orders']>0).sum()-bought)
            assert lost>=0 and bought-closed==int(z['trades'][:,-1].sum())
        pair = '—'
        if n==82 and key!='K1':
            with np.load(folder/(key+'2.npz')) as x:
                d = x['gross']-x['fee']-once
                pair = ' / '.join(f'{100*d[a.rubrics(dates)[h]].sum():+.3f}' for h in HALVES)
        print(f'| {key} | {bought} | {lost} | {closed} | {bought-closed} | {count} | {done} | {pair} |')


if __name__=='__main__':
    report(int(sys.argv[1]),sys.argv[2])
