from sale144 import a,table,load
import sys
import numpy as np


def compare(n,refs,fields):
    ds = a.read_dates()
    x = load(n,['main_P','fee','gross','main_events'])
    rows = []
    for key,pair in zip('ABC',refs.split(',')):
        for mask in ['h1','h2']:
            select = a.rubrics(ds)[mask]
            for ref in pair.split('+'):
                item,b = x[key],x[ref]
                def channel(y):
                    return y['main_P'][-len(select):][select]
                diff = channel(item)!=channel(b)
                delta = (item['gross']-item['fee']-b['gross']+b['fee'])[select]*100
                counts = item['main_events'][-len(ds)*9:][select.repeat(9)].sum((0,2))
                rows.append([key,mask,ref,*counts,len(set(ds[select][diff.any(1)].astype('datetime64[M]'))),
                            diff.any(0).sum(),round(delta.sum(),4),round(delta.min(),4),round(delta.max(),4)])
    print(table(['Идея','Часть','Пара',*fields,'Месяцев','Имён','Разность','Худший день','Лучший день'],rows))


if __name__=='__main__':
    compare(int(sys.argv[1]),sys.argv[2],sys.argv[3].split(','))
