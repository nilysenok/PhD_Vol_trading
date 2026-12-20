"""Link restored nominations to an actual purchase and prior ownership."""
import numpy as np
from read3 import load,table,a


def describe():
    x = load(187,fields=['main_fills','rights','main_reasons','ranking'])
    dates = a.read_dates()
    rows = []
    for key in 'ABCDEF':
        b = x[key]
        rights = b['rights'][::9]
        fills = b['main_fills']>0
        start = len(rights)-len(dates)
        fresh = rights&~np.vstack([np.zeros((1,17),bool),rights[:-1]])
        for half in ('h1','h2'):
            count = np.zeros(6,int)
            m = a.rubrics(dates)[half]
            for t,j in np.argwhere(fresh):
                if not m[t-start]:
                    continue
                end = t+np.where(np.r_[~rights[t:,j],True])[0][0]
                bought = fills[9*t:9*end,j].any()
                repeat = rights[:t,j].any()
                count[2*int(repeat):2*int(repeat)+2] += [1,bought]
                if b['main_reasons'][t,j] in (2,5):
                    count[4:] += [1,bought]
            rows.append([key,half,*count])
    print(table(['Книга','Часть','Первые','Куплено','Повторные','Куплено',
                 'После ожидания','Куплено'],rows))


if __name__=='__main__':
    describe()
