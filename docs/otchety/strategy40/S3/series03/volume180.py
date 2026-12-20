"""Report trade fractions separately from opening and closing orders."""
import numpy as np
from read3 import load,table,a


def describe():
    keys = ['held','fills','weight','topups','rebalance','C','rights']
    b = load(180,fields=['main_'+k for k in keys])
    for key,other in [('A','D'),('B','E'),('B','H')]:
        for f in ('main_held','main_fills'):
            np.testing.assert_array_equal(b[key][f],b[other][f])
    rows = []
    dates = a.read_dates()
    for key in 'ABDEH':
        for name in ('h1','h2'):
            mask = a.rubrics(dates)[name]
            m = mask.repeat(9)
            x = b[key]
            def values(k,alt):
                return x.get('main_'+k,alt)[-len(m):][m]
            f = x['main_fills'][-len(m):][m]
            w = values('weight',x['main_held'])
            delta = values('rebalance',x['main_fills'])
            top = values('topups',np.zeros_like(x['main_fills']))
            paid = 100*x['main_C'][-len(mask):][mask].sum()/17
            turnover = abs(delta).sum()/3
            assert abs(paid-.05*turnover)<1e-10
            rows.append([key,name,int(((f>0)&(w<1)).sum()),int(((f==0)&(delta<0)).sum()),
                         int(top.sum()),int(((f==0)&(delta>0)).sum()),int((f!=0).sum()),
                         round(turnover,4),round(paid,5)])
    print(table(['Книга','Часть','Неполных покупок','Сокращений','Заявок пополнения',
                 'Пополнений','Открытий и выходов','Оборот в капиталах','Расходы, п.п.'],rows))


if __name__=='__main__':
    describe()
