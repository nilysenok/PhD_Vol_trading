"""Measure the first actual purchase within each uninterrupted grant."""
import sys
import numpy as np
from read3 import load,table,a


def grants(n):
    books = load(n,fields=['rights','ranking','main_fills','trades','main_held'])
    ds = a.read_dates()
    rows = []
    for key in 'ABCDEFH':
        b = books[key]
        r = b['rights'][::9].astype(bool)
        offset = len(r)-len(ds)
        fresh = r&~np.vstack((np.zeros((1,17),bool),r[:-1]))
        assert not fresh[:offset].any() and not (fresh[offset:].any(1)&~b['ranking']).any()
        deals = {(int(j),int(t)):(v,int(edge)) for j,t,_,v,edge in b['trades']}
        assert set(deals)=={(j,t) for t,j in np.argwhere(b['main_fills']>0)}
        for part in ('h1','h2'):
            count = entered = carry = late = edge = 0
            net = tail = 0.
            for i,j in np.argwhere(fresh):
                if not a.rubrics(ds)[part][i-offset]:
                    continue
                count += 1
                carry += int(b['main_held'][9*i-1,j])
                stop = i+np.flatnonzero(np.r_[~r[i:,j],True])[0]
                ids = np.flatnonzero(b['main_fills'][9*i:9*stop,j]>0)
                if ids.size:
                    entered += 1
                    late += ids[0]>=9
                    amount,trunc = deals[j,9*i+ids[0]]
                    edge += trunc
                    tail += trunc*amount
                    net += (1-trunc)*amount
            rows.append([key,part,count,carry,entered,round(entered/count,3) if count else '—',
                         late,round(net,3),edge,round(tail,3)])
    print('Период по дате выдачи. Для каждого непрерывного права учтена первая покупка до потери права. '
          'Доход после покупки по всей сделке с расходами. Выход может перейти в другую часть.\n')
    print(table(['Книга','Часть','Выдач','Уже открыто','Куплено','Доля','После первого дня',
                 'Закрытые, п.п.','Осталось','Остаток, п.п.'],rows))


if __name__=='__main__':
    grants(int(sys.argv[1]))
