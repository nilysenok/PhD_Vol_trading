import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    previous,today=d['metals'][i-1:i+1]
    pool=d['fresh'][i-2:i].all(0)
    if today[0]==0 or pool.sum()<9:
        return p.base.copy()
    ratios=np.zeros(17)
    ratios[pool]=np.round(d['c'][i-1,pool]/d['c'][i-2,pool],12)
    med=np.median(ratios[pool])
    raw=(today[6:10]>0).sum()
    up=(today[10:14]>0).sum()
    if key in 'ADG':
        potential=~held[-1] & (ratios<=med)
        trigger={'A':raw>=3 and (today[10:14]<0).sum()>=3,
                 'D':today[5]>0,'G':raw>=3}[key]
    elif key in 'BEI':
        potential=held[-1] & (ratios<1)
        trigger=not {'B':today[5]<0 and up==4,'E':today[5]<0,'I':raw==4}[key]
    else:
        potential=(ratios>1)&(ratios<med)
        trigger=bool(previous[0]) and {
            'C':(previous[10:14]>0).sum()>=3 and up<3,
            'F':previous[5]>0 and today[5]<=0,
            'J':(previous[6:10]>0).sum()>=3 and raw<3}[key]
    stop=potential & pool & p.base & trigger
    trace[stop]=1
    return p.base & ~stop
