import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    f=d['balances'][i]
    active=bool(f[0]) if key in 'ABC' else key not in 'DEF' or bool(f[16])
    if not active:
        return p.base.copy()
    o=d['hour_o'][i-1,0].round(12)
    c=d['hour_c'][i-1,8].round(12)
    pool=(o>0)&(c>0)&np.isfinite(o)&np.isfinite(c)
    if key in 'ADG':
        deny=~held[-1]&pool&(c<o)&(key!='A' or max(f[1:3])<0)
    elif key in 'BEI':
        if pool.sum()<9 or 2*(pool&(c<o)).sum()<=pool.sum():
            return p.base.copy()
        deny=held[-1]&pool
        if key=='B' and min(f[1:3])>0:
            for j in np.flatnonzero(deny&p.base):
                buy=np.flatnonzero(fills[:,j]>0)[-1]
                deny[j]=c[j]<=d['hour_o'][buy//9,buy%9,j].round(12)
    else:
        if key=='C' and not (f[5] and f[1]<0 and f[6]<0):
            return p.base.copy()
        prev=d['hh'][i-2].round(12)
        deny=held[-1]&p.valid&d['fresh'][i-2]&(prev==1)&(p.x<1)
    trace[deny&p.base]=1
    return p.base&~deny
