"""Independent eligibility, price ranks, ties and owner sets."""
from statistics import median
import numpy as np
LIVE='ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    names=set(p.base)
    a,move=d['ru'][i]
    if a==0 or (move!=1 and key in 'ABCGIJ'):
        return names
    price={}
    for j in range(17):
        series=d['c'][i-6:i,j]
        if all(d['fresh'][i-6:i,j]) and min(series)>0 and all(np.isfinite(series)):
            price[j]=series
    if len(price)<9:
        return names
    def quotient(offset):
        v={j:np.round(arr[-1]/arr[offset],12) for j,arr in price.items()}
        return v,np.round(median(v.values()),12)
    slow,m=quotient(0)
    fast,n=quotient(-2)
    owners=set(np.where(held[-1])[0])
    active=set(price)&p.active
    available=names&active-owners
    if key in ('A','D','G'):
        remove={j for j in available if key=='G' or slow[j]<=m}
    elif key in ('B','I','E'):
        remove={j for j in names&active&owners if fast[j]<1 and (key=='I' or n>1)}
    else:
        out=[j for j in available if slow[j]<=m]
        incoming=(active&p.passed&set(p.first[:3]))-names-owners
        fresh=[j for j in incoming if p.x[j]==1 and
               all(np.round(x,12)<np.round(price[j][-1],12) for x in price[j][:-1])]
        if not (out and fresh and n>1 and len(owners)<3):
            return names
        remove={min(out,key=lambda j:(slow[j],j))}
        if key in ('C','F'):
            names.add(min(fresh))
            trace[min(fresh)]=2
    for j in remove:
        trace[j]=1
    return names-remove
