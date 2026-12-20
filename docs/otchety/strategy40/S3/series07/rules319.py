import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    covered,event,h,week=d['schedule'][t]
    if not covered or not (week==4 and not event if key in 'DEF' else event):
        return p.base.copy()
    o=d['hour_o'][t,0].round(12)
    a,b,c=d['hour_c'][t,[2,3,8]].round(12)
    stack=np.vstack((o,a,b,c))
    pool=(np.isfinite(stack)&(stack>0)).all(0)
    size=pool.sum()
    if size<9:
        return p.base.copy()
    active=held[-1]&p.base&pool
    if key in 'ADG':
        deny=p.base&pool&~held[-1]&(c<=o)
        if key!='G':
            deny&=(a>o)&(b>o)
    elif key in 'BEI':
        deny=np.zeros(17,bool)
        if active.sum()>=2:
            score=np.round(c/o,12)
            j=np.argmin(np.where(active,score,np.inf))
            end=np.round(c/b,12)
            if key=='I':
                deny[j]=score[j]<=np.median(score[pool])
            else:
                deny[j]=end[j]<=np.median(end[pool])
    else:
        deny=active&(2*((c<=o)&pool).sum()>size)
        if key=='J':
            deny&=c<o
        else:
            deny&=(c<a)&(2*((a>o)&pool).sum()>size)
    trace[deny]=1
    return p.base&~deny
