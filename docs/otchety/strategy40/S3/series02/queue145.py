from sale144 import load,a,table
import numpy as np


def counts():
    ds = a.read_dates()
    books = load(145,['main_events','main_fills','main_P'])
    rows = []
    for key,ref in zip('ABC','GGJ'):
        for half in ('h1','h2'):
            part = a.rubrics(ds)[half]
            pick = part.repeat(9)
            x = books[key]
            def series(k,f):
                return books[k][f][-len(pick):][pick]
            def buys(k):
                return series(k,'main_fills')>0
            active = x['main_P'][-len(ds):][part]!=books[ref]['main_P'][-len(ds):][part]
            ch = series(key,'main_events')
            rows.append([key,half,ch[:,0].any(1).sum(),ch[:,1].sum(),ch[:,2].sum(),
                         (buys('H')&~buys(key)).sum(),(buys(key)&~buys('H')).sum(),
                         len(set(ds[part][active.any(1)].astype('datetime64[M]'))),active.any(0).sum()])
    print(table(['Идея','Часть','Групп','Отсрочек','Отказов по местам','Покупки только H',
                 'Только идея','Месяцев к паре','Имён к паре'],rows))


if __name__=='__main__':
    counts()
