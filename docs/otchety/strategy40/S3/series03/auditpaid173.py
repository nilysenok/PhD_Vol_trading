"""Actual entitled carry versus historical feature checks. Read only the signed arrays."""
import numpy as np
from read3 import load,flow3,a,table


def audit():
    labels = ['main','entry','exit','both']
    cols = ('held','reasons','events','fills','orders','P','G','C')
    x = load(173,fields=['rights']+[name+'_'+f for name in labels for f in cols])
    for one,other in [('D','H'),('C','F')]:
        for tag in ['rights']+['main_'+f for f in ('held','fills','orders','P','G','C')]:
            np.testing.assert_array_equal(x[one][tag],x[other][tag])
    old = load(130,flow3.S2,['main_paid','main_known'])['A']
    raw,known = old['main_paid'],old['main_known']
    rows = []
    dates = a.read_dates()
    for k in 'ABCDEF':
        p = x[k]
        for label in labels if k=='A' else ['main']:
            h = p[label+'_held']
            counts = p[label+'_reasons']
            possible = np.roll(h,1,axis=0)&(known>0)
            if k=='A':
                used = np.zeros_like(known,dtype=bool)
                for i,j in zip(*np.where(counts)):
                    stop = i*9
                    assert h[stop-1,j]
                    start = 1+np.flatnonzero(~h[:stop,j])[-1]
                    eligible = possible[start+1:stop,j]
                    assert eligible.any()
                    used[start+1:stop,j] |= eligible
            for half in ('h1','h2'):
                idx = a.rubrics(dates)[half]
                def total(z):
                    return z[-len(idx)*9:][idx.repeat(9)].sum()
                steps = counts[-len(idx):][idx]
                rows.append([k,label,half,int(total(possible)),int(total((raw>known)&np.roll(h,1,axis=0))),
                             int(total(used)) if k=='A' else '—',int((steps>0).sum()),int((steps==2).sum())])
    print(table(['Книга','Срок','Часть','С подтверждением','Без него','В A','Проверок','Запретов'],rows))


if __name__=='__main__':
    audit()
