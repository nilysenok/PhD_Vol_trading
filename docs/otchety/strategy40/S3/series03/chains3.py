"""Remove entire observed runs of disagreement. This does not rebuild counterfactual trades."""
import numpy as np
from read3 import load,a,table
import sys


def runs(n,refs='H,H,H'):
    x = load(n,fields=['rights','main_held','main_G','main_C'])
    ds = a.read_dates()
    count = len(ds)
    rows = []
    for key,ref in zip('ABC',refs.split(',')):
        d,e = x[key],x[ref]
        diff = np.zeros(count,bool)
        for label in ('rights','main_held'):
            diff |= (d[label]!=e[label])[-count*9:].reshape(count,-1).any(1)
        for label in ('main_G','main_C'):
            diff |= (np.abs(d[label]-e[label])>1.e-12)[-count:].any(1)
        delta = (d['main_G']-d['main_C']-e['main_G']+e['main_C'])[-count:].mean(1)*100
        edges = np.diff(np.r_[False,diff,False].astype(int))
        spans = [(l,r,delta[l:r].sum()) for l,r in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0))]
        assert abs(sum(u for _,_,u in spans)-delta.sum())<1.e-7
        if spans:
            i,j,high = max(spans,key=lambda trip:trip[2])
            rows.append([key,ref,len(spans),max(r-l for l,r,_ in spans),
                         str(ds[i]),str(ds[j-1]),round(high,4),round(delta.sum()-high,4)])
        else:
            rows.append([key,ref,0,0,'—','—',0.,0.])
    print(table(['Идея','Пара','Отрезки','Макс. сессий','Лучший от','По','Вклад','Остаток'],rows))


if __name__=='__main__':
    runs(int(sys.argv[1]),*sys.argv[2:])
