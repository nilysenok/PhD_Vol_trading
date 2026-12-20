import numpy as np

LIVE = "ABCDEFGIJ"


from daily3 import frame
from datetime import date


def decide(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    z=d['index_notice']
    a,b=z[t,1:3]
    month,dom=z[t,6:8]
    keep=p.base.copy()
    if key in 'DEF':
        if month not in (3,6,9,12) or dom<16 or z[t-1,6]!=month or z[t-1,7]>=16:
            return keep
        f=t-1
        while f>0 and z[f-1,6]==month:
            f-=1
        prior=f-1
    else:
        if not z[t,8] or not z[t-1,0] or (key in 'ABC' and a+b==0):
            return keep
        f=t-1
        while f>0 and z[f-1,0]:
            f-=1
        issue=date.fromordinal(int(z[t,9]))
        prior=f-1-int(tuple(z[f-1,6:8])==(issue.month,issue.day))
    if prior<0 or f>=t or not d['row'][f]:
        return keep
    c=d['hour_c'][t,8].round(12)
    good=(c>0)&np.isfinite(c)
    if key in 'ADG':
        early,late=d['hour_c'][[prior,t-1],8].round(12)
        cut=good&~held[-1]&(late>early)&(early>=c)&np.isfinite(late)&np.isfinite(early)
    elif key in 'BEI':
        op=d['hour_o'][t,0].round(12)
        pool=good&(op>0)&np.isfinite(op)
        if pool.sum()<9 or 2*(pool&(c<op)).sum()<=pool.sum():
            return keep
        cut=pool&held[-1]
        if key=='B':
            cut&=c<=op
    else:
        cut=np.zeros(17,bool)
        j=frame(d,f).lead
        k=frame(d,t).lead
        if j is not None and k is not None and j!=k:
            cut[j]=not held[-1,j] and (fills[9*f:,j]>0).any()
    trace[cut&keep]=1
    return keep&~cut
