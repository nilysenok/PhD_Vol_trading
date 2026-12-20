"""Completed extensions and missing purchases from signed executions, with no price reload."""
import numpy as np
from read4 import load,table,a
import sys


def trace(right,base,orders,fills,held):
    assert right.shape==base.shape
    assert not (fills[~base]>0).any() and not (orders[~base]>0).any()
    active = (right&~base)[::9]
    byday = np.vstack((np.zeros((1,17),bool),active[:-1]))
    rows = []
    for i,j in zip(*np.where(active&~byday)):
        t = i*9
        assert t and held[t-1,j]
        rejoin = np.flatnonzero(base[t:,j])
        giveup = np.flatnonzero(fills[t:,j]<0)
        sold = int(giveup[0]) if len(giveup) else len(fills)
        back = int(rejoin[0]) if len(rejoin) else len(fills)
        status = 'edge' if min(sold,back)==len(fills) else 'sale' if sold<=back else 'back'
        rows.append((i,j,status))
    return rows


def show(n):
    fields = ['rights','main_fills','main_held','main_orders','main_G','main_C','main_P']
    x = load(n,fields=fields)
    dates = a.read_dates()
    ref = x['H']
    rows = []
    for key in 'ABCDEF':
        b = x[key]
        episodes = trace(b['rights'],ref['rights'],b['main_orders'],b['main_fills'],b['main_held'])
        offset = len(b['rights'])//9-len(dates)
        for h in ('h1','h2'):
            mask = a.rubrics(dates)[h]
            group = [(i-offset,j,v) for i,j,v in episodes if mask[i-offset]]
            close = [(i,j) for i,j,v in group if v=='sale']
            missing = (ref['main_fills']>0)&(b['main_fills']<=0)
            rows.append([key,h,len(group),len(close),len(set(dates[i].astype('datetime64[M]') for i,j in close)),
                len(set(j for i,j in close)),sum(v=='back' for i,j,v in group),
                sum(v=='edge' for i,j,v in group),missing[-9*len(mask):][mask.repeat(9)].sum()])
    print(table(['Книга','Часть','Начато','Продано','Месяцы','Имён','Снова H','На краю',
                 'Нет той же покупки H'],rows))
    print()
    rows = []
    for k in 'ABC':
        b = x[k]
        for j in ('DEF' if k=='A' else 'D'):
            c = x[j]
            for h in ('h1','h2'):
                m = a.rubrics(dates)[h]
                def data(y,kind):
                    return y['main_'+kind][-len(m):][m]
                changes = {v:data(b,v)-data(c,v) for v in 'PGC'}
                diff = np.logical_or.reduce([np.abs(v)>1e-12 for v in changes.values()])
                net = 100*(changes['G']-changes['C']).sum()/17
                rows.append([k,j,h,len(set(dates[m][diff.any(1)].astype('datetime64[M]'))),
                             diff.any(0).sum(),round(net,4)])
    print(table(['Идея','Контроль','Часть','Месяцев','Имён','Разность'],rows))


if __name__=='__main__':
    show(int(sys.argv[1]))
