"""Separate changes in fractional exposure from permission and execution changes."""
import sys
import numpy as np
from read4 import load,table,a


def describe(n):
    keys = ['held','fills','weight','topups','reductions','rebalance','P','G','C',
            'nominal_P','nominal_G','nominal_C']
    b = load(n,fields=['main_'+k for k in keys])
    rows = []
    dates = a.read_dates()
    for key in 'ABCDEF':
        for name in ('h1','h2'):
            mask = a.rubrics(dates)[name]
            m = mask.repeat(9)
            x = b[key]
            def values(k):
                return x['main_'+k][-len(m):][m]
            def total(k):
                return x['main_'+k][-len(mask):][mask].sum()/17
            f,w,delta = map(values,['fills','weight','rebalance'])
            paid = 100*total('C')
            turnover = abs(delta).sum()/3
            assert abs(paid-.05*turnover)<1e-10
            net = total('G')-total('C')
            ref = total('nominal_G')-total('nominal_C')
            p = total('P')
            old = total('nominal_P')
            rows.append([key,name,int(((f>0)&(w<1)).sum()),int(values('reductions').sum()),
                         int(((f==0)&(delta<0)).sum()),int(values('topups').sum()),
                         int(((f==0)&(delta>0)).sum()),int((f!=0).sum()),w[-1].sum(),
                         round(turnover,4),round(paid,5),round(100*(net-ref),3),
                         round(100*(net-ref*p/old),3) if old else '—'])
    print(table(['Книга','Часть','Покупки ½','Заявки снять','Сняли ½','Заявки добавить',
                 'Добавили ½','Входы и выходы','Остаток мест','Оборот в капиталах','Расходы п.п.',
                 'К целому на тех же сделках','При равной загрузке'],rows))


if __name__=='__main__':
    describe(int(sys.argv[1]))
