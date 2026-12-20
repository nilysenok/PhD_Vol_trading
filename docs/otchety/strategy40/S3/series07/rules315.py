import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    rows=d['metals'][i-1:i+1]
    if not rows[1,0] or (key not in 'BEI' and not rows[0,0]):
        return p.base.copy()
    signs=rows[:,10:14]
    v=rows[:,14:].round(10)
    prev,now=(signs>0).sum(1)
    first,second=np.round(v.sum(1),10)
    if key in 'ADG':
        possible=~held[-1]
        split=now==2 and (signs[1]<0).sum()==2
        act={'A':prev==4 and split,'D':split,'G':first>0 and second<=0}[key]
    elif key in 'BEI':
        possible=~held[-1]
        unique=(np.round(second-v[1],10)<=0).sum()==1
        act={'B':second>0 and unique,'E':now==1,'I':second>0}[key]
    else:
        possible=held[-1]&d['fresh'][i-2:i].all(0)&(d['c'][i-1].round(12)<d['c'][i-2].round(12))
        a,b=np.round(np.median(v,axis=1),10)
        act=not {'C':now>prev and b<a,'F':now>prev,'J':second>first}[key]
    denied=p.base&possible&act
    trace[denied]=1
    return p.base & ~denied
