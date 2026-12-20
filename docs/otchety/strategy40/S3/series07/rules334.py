import numpy as np

LIVE = "ABCDEFGIJ"


def shape(v):
    total=int(sum(v))
    point,top,bottom=None,-1,1
    for b in range(3,7):
        early=int(sum(v[:b]))
        num,den=abs(b*total-9*early),b*(9-b)
        if num*bottom>top*den:
            point,top,bottom=b,num,den
    first=int(sum(v[:point]))
    fall=point*total<9*first
    return (fall,fall and total<first and max(v[-3:])*point<first,
            fall and sum(v[-2:])*point>2*first)


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    if i<3:
        return p.base.copy()
    o,c=[d['hour_'+k][i-2:i] for k in ('o','c')]
    ok=(np.isfinite(o)&np.isfinite(c)&(o>0)&(c>0)).all(axis=(0,1))
    available=p.base&ok&(held[-1] if key not in 'CFJ' else ~held[-1])
    if not available.any():
        return p.base.copy()
    paths=np.zeros((2,9,17),np.int64)
    paths[:,:,ok]=np.rint(np.log(c[:,:,ok]/o[:,:,ok])*1e12).astype(np.int64)
    prev,now=paths
    depth=-now.sum(0)
    width=np.ptp(prev,axis=0)
    deny=np.zeros(17,bool)
    if key in 'CFJ':
        if ok.sum()<9:
            return p.base.copy()
        votes=np.array([shape(now[:,j])[0] for j in np.flatnonzero(ok)]) if key=='C' else (
            depth[ok]>0 if key=='F' else depth[ok]>width[ok])
        if votes.sum()*2>ok.sum():
            deny=available
    else:
        last=c[:,8].round(12)
        for j in np.flatnonzero(available&(last[1]<last[0])):
            if key in 'ADG':
                x=d['hour_c'][i-3,8,j]
                if not (held[-10,j] and np.isfinite(x) and x>0 and x.round(12)<=last[0,j]):
                    continue
                deny[j]={'A':shape(now[:,j])[1],'D':depth[j]>0,'G':depth[j]>width[j]}[key]
            else:
                deny[j]={'B':not shape(now[:,j])[2],'E':depth[j]>=prev[:,j].sum(),
                         'I':2*depth[j]>width[j]}[key]
    trace[deny]=1
    return p.base&~deny
