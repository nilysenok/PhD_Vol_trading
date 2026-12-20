import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    f=d['balances'][i]
    active={'A':f[5] and f[6]<0 and f[1]<=0,'D':f[0] and f[1]<=0,
            'B':f[5] and f[6]<0 and f[1]>0 and f[9]<=0,'E':f[0] and f[1]>0,
            'C':f[5] and max(f[6],f[7],f[9],f[10])<0 and min(f[1],f[2])>0,
            'F':f[0] and min(f[1],f[2])>0}.get(key,f[16])
    if not active:
        return p.base.copy()
    if key in 'ADG':
        a=d['hour_o'][i-1,0].round(12)
        b=d['hour_c'][i-1,8].round(12)
        deny=(~held[-1])&np.isfinite(a)&(b>0)&(b<=a)
    elif key in 'BEI':
        y,t=d['c'][i-2:i].round(12)
        deny=held[-1]&d['fresh'][i-2:i].all(0)&(y>t)&(t>0)&np.isfinite(y)
    else:
        if len(p.price)<9:
            return p.base.copy()
        deny=~held[-1]&p.full&(p.y>1)&(p.x<p.x[p.price[0]])
    trace[deny&p.base]=1
    return p.base&~deny
