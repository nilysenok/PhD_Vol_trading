"""One attempt per new right and personal trend, independent of the order class."""
from read3 import load,table,a
import numpy as np


def audit():
    labels = ('main','entry','exit','both')
    b = load(181,fields=['state']+[x+'_'+s for x in labels for s in
             ('rights','orders','fills','reasons')])
    dates = a.read_dates()
    x = b['B']
    cut = len(x['state'])-9*len(dates)
    for lag in labels:
        rights = x[lag+'_rights']
        orders = x[lag+'_orders']
        exempt = np.logical_and.accumulate(rights[cut:],axis=0)
        live = rights[cut:]&x['state'][cut:]&~exempt
        assert not ((orders[cut:]>0)&~(live|exempt)).any()
        assert (np.sum(x[lag+'_reasons']==2,axis=1)<=1).all()
        for j in range(17):
            blocks = (~live[:,j]).cumsum()
            taken = blocks[(orders[cut:,j]>0)&live[:,j]]
            assert len(np.unique(taken))==len(taken)
    rows = []
    for k in 'ABCDEF':
        x = b[k]
        for half in ('h1','h2'):
            mask = a.rubrics(dates)[half]
            codes = x['main_reasons'][-len(dates):][mask]
            counts = [(codes==i).sum() for i in range(1,5)]
            orders,fills = [x['main_'+f][cut:][mask.repeat(9)] for f in ('orders','fills')]
            rows.append([k,half,*counts,(orders>0).sum(),(fills>0).sum(),(fills<0).sum()])
    print(table(['Книга','Часть','Отмены','Права','Цена < 0','Цена ≥ 0','Поручений купить',
                 'Покупок','Продаж'],rows))


if __name__=='__main__':
    audit()
