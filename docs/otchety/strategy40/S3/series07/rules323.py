import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    known,_,_,w,_,post=d['fomc'][t]
    if key in 'ABC' and not post:
        return p.base.copy()
    if key in 'DEF' and not (known and w in (3,4) and not post):
        return p.base.copy()
    old_c=d['hour_c'][t-1,8].round(12)
    start=d['hour_o'][t,0].round(12)
    finish=d['hour_c'][t,8].round(12)
    vals=np.stack((old_c,start,finish))
    ok=(np.isfinite(vals)&(vals>0)).all(axis=0)
    if ok.sum()<9:
        return p.base.copy()
    def change(a,b):
        return np.divide(a,b,out=np.zeros(17),where=ok).round(12)
    n=change(start,old_c)
    v=change(finish,start)
    x=change(finish,old_c)
    if key in 'ADG':
        deny=~held[-1]&(n>1)&(v<1)
    elif key in 'BEI':
        mid=np.median(x[ok])
        deny=held[-1]&(np.median(n[ok])<1<=mid)&(x<mid)
    else:
        deny=held[-1]&(n<np.median(n[ok]))&(v<=np.median(v[ok]))
    trace[deny&ok&p.base]=1
    return p.base&~(deny&ok)
