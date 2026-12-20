from sale144 import load,a,table
import numpy as np


def compare():
    x = load(148,['ranking','main_orders','rights','main_P','fee','gross'])
    dates = a.read_dates()
    rows = []
    for key,controls in zip('ABC',('HP','GQ','GQ')):
        for half in ('h1','h2'):
            mask = a.rubrics(dates)[half]
            for ref in key+controls:
                u,b = x[key],x[ref]
                rights = b['rights'][::9][-len(dates):]
                changes = (rights!=np.vstack((np.zeros((1,17),bool),rights[:-1]))).any(1)
                assert not (changes&~b['ranking']).any()
                delta = (u['gross']-u['fee']-b['gross']+b['fee'])[mask].sum()*100
                different = (u['main_P']!=b['main_P'])[-len(dates):][mask]
                rows.append([key,half,ref,b['ranking'][mask].sum(),changes[mask].sum(),
                    (b['main_orders'][-len(dates)*9:][mask.repeat(9)]>0).sum(),
                    len(set(dates[mask][different.any(1)].astype('datetime64[M]'))),
                    different.any(0).sum(),round(delta,4)])
    print(table(['Идея','Часть','Книга','Публикаций','Смен','Заявок на вход',
                 'Различных месяцев','Имён','Разность к книге'],rows))


if __name__=='__main__':
    compare()
