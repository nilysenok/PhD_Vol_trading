import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    u=i-1
    pos=held[-1]
    begin=s.setdefault('since',np.full(17,-1))
    begin[~p.base]=-1
    active=begin>=0
    known,event,_,dow=d['schedule'][i]
    today=known and (dow==4 and not event if key in 'GIJ' else event)
    closing=d['hour_c']
    c=closing[u,8].round(12)
    good=np.isfinite(c)&(c>0)
    restore=~pos&active
    fresh=p.base&~active&bool(today)
    if key in 'ADG':
        o=d['hour_o'][u,0].round(12)
        fresh&=pos&good&np.isfinite(o)&(c<o)
        if key!='D':
            j=np.where(restore)[0]
            restore[j]&=good[j]&(c[j]>=closing[begin[j]-1,8,j].round(12))
    elif key in 'BEI':
        fresh&=~pos
        if key!='E' and restore.any():
            prev=closing[u-1,8].round(12)
            pool=good&np.isfinite(prev)&(prev>0)
            ratio=np.divide(c,prev,out=np.zeros(17),where=pool).round(12)
            restore&=pool&(ratio>1)
            restore&=ratio>(np.median(ratio[pool]) if pool.sum()>=9 else np.inf)
    else:
        fresh&=pos
        if key!='F':
            j=np.where(restore)[0]
            anchor=closing[begin[j],3,j].round(12)
            restore[j]&=~np.isfinite(anchor)|(anchor<=0)|(good[j]&(c[j]>anchor))
    begin[restore]=-1
    begin[fresh]=i
    trace[begin>=0]=1
    return p.base&(begin<0)
