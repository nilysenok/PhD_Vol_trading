import numpy as np
from statistics import median


def score(cal,k,c,payment,years,live):
    active = -1
    finished = []
    for q in range(1,len(k)):
        if k[q] and not k[q-1]:
            active = q
        if not k[q] and active>=0:
            if live[active]:
                finished.append((active,q))
            active = -1
    age = len(k)-1-active if active>=0 else None
    income = np.log(c[1:]/c[:-1])+payment[1:]
    byyear = {}
    ratios,net = [],[]
    for left,right in finished:
        change = np.log(c[right]/c[left])+sum(payment[left+1:right+1])
        byyear.setdefault(years[right],[]).append(change-.001)
        if age is not None and left+age<right:
            residual = sum(income[left+age:right])
            turnover = sum(abs(income[left:right]))
            ratios.append(residual/turnover if turnover>1e-14 else 0.)
            net.append(residual-abs(min(0,residual))-.001)
    a = sum(median(v) for v in byyear.values())/len(byyear) if len(byyear)>1 and len(finished)>=3 else np.nan
    if len(net)<3:
        return a,np.nan,np.nan
    return a,sum(ratios)/len(net),sum(net)/len(net)
