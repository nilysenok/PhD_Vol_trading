"""Reconcile expiry at the scheduled open, full-capacity denial and rollover from signed arrays."""
import sys
import numpy as np
from tables6 import table,load
from queue5 import matched


def audit(n):
    fields = ['rolled','orders','fills','expired','denied','reasons','held','rights']
    timing = dict(main=1,entry=2,exit=1,both=2)
    books = load(n,fields=[tag+'_'+f for tag in timing for f in fields])
    rows = []
    for label in 'ABCDEFGIJ':
        for tag,delay in timing.items():
            b = books[label]
            if tag+'_orders' not in b:
                continue
            x = {k:b[tag+'_'+k] for k in fields}
            orders,tries,roll = matched(x,delay)
            buys = (x['fills']>0).sum()
            assert (x['held'].sum(1)<=3).all()
            assert not ((x['fills']>0)&~x['rights']).any()
            assert not (x['denied']&(x['held'].sum(1)<3)[:,None]).any()
            rest = orders-tries-roll
            assert rest>=0
            reason = x['reasons']
            codes = ', '.join(f'{v} → {(reason==v).sum()}' for v in np.unique(reason) if v)
            rows.append([label,tag,orders,buys,x['expired'].sum(),x['denied'].sum(),
                         roll,rest,codes or '—'])
    print(table(['Имя','Сроки','Приказы','Покупки','Нет цены','Нет места','Смена прав',
                 'Прочие и край','Метки'],rows))


if __name__=='__main__':
    audit(int(sys.argv[1]))
