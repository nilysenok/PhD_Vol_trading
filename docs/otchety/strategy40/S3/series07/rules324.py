import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    active,a,b,_,_,_,month,dom=d['index_notice'][i,:8]
    if not (month%3==0 and 1<=dom<=15 if key in 'DEF' else active):
        return p.base.copy()
    ok=d['fresh'][i-2:i].all(0)
    if ok.sum()<9:
        return p.base.copy()
    r=np.divide(d['c'][i-1],d['c'][i-2],out=np.zeros(17),where=ok).round(12)
    weak=r<1
    if key in 'ADG':
        cut=~held[-1]&weak&(key!='A' or (a>0 and b>0))
    elif key in 'BEI':
        broad=2*weak[ok].sum()>ok.sum()
        cut=held[-1]&(r<np.median(r[ok]))&broad&(key!='B' or b>a)
    else:
        cut=held[-1]&weak
        if key=='C' and a>b and p.lead is not None:
            cut[p.lead]=False
    trace[p.base&ok&cut]=1
    return p.base&~(ok&cut)
