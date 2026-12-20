import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    valid,event,h,week=d['schedule'][i]
    if not valid:
        return p.base.copy()
    lead=int(key in 'CFJ')
    timed=h==lead if key in 'ABC' else (week==4-lead and h>lead if key in 'DEF' else h==lead+7)
    if not timed:
        return p.base.copy()
    if key in 'ADG':
        cut=~p.prev&~held[-1]
    else:
        pool=d['fresh'][i-2:i].all(0)
        if pool.sum()<9:
            return p.base.copy()
        q=np.zeros(17)
        q[pool]=(d['c'][i-1,pool]/d['c'][i-2,pool]).round(12)
        if key in 'BEI':
            cut=~held[-1]&(2*(q>1).sum()>pool.sum())
        else:
            cut=held[-1]&pool&(q<1)&(q<np.median(q[pool]))
    block=p.base&cut
    trace[block]=1
    return p.base & ~block
