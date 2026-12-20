import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    known,end,start,w,m,_=d['fomc'][p.day]
    if key in 'ABC':
        active=known and end
    elif key in 'DEF':
        active=known and not (end or start) and w in (2,3)
    else:
        active=key!='G' or (w==2 and 1<=m<=7)
    if not active:
        return p.base.copy()
    pos=held[-1]
    deny=p.base&~pos
    if key not in 'ADG':
        t=p.day-1
        op=d['hour_o'][t,0].round(12)
        cl=d['hour_c'][t,8].round(12)
        valid=np.isfinite(op)&np.isfinite(cl)&(op>0)&(cl>0)
        if key in 'BEI':
            prev=d['hour_c'][t-1,8].round(12)
            valid&=np.isfinite(prev)&(prev>0)
            night=np.divide(op,prev,out=np.zeros(17),where=valid).round(12)
            intra=np.divide(cl,op,out=np.zeros(17),where=valid).round(12)
            deny=p.base&pos&valid&(night>1)&(night>intra)&(cl>prev)
        else:
            deny&=(pos.sum()==2)&(np.sum(p.base&pos&valid&(cl<op))==2)
    trace[deny]=1
    return p.base&~deny
