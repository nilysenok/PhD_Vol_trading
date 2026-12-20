import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    if i<64:
        return team
    prices=d['c'][i-64:i]
    valid=(d['fresh'][i-64:i]&np.isfinite(prices)&(prices>0)).all(0)
    pool=np.flatnonzero(valid)
    if len(pool)<9:
        return team
    c=prices[:,pool]
    center=c[:-1].mean(0)
    ratio=np.round(c[-1]/center,12)
    limit=np.round(1+np.abs(c[:-1]-center).mean(0)/center,12)
    hot=ratio>limit
    leaders=np.argsort(-ratio,kind='stable')[:2]
    z=np.rint(np.log(c[-20:]/c[-21:-1])*1.e12).astype(np.int64)
    for r in np.flatnonzero(team[pool]):
        j=pool[r]
        h=leaders[0] if r!=leaders[0] else leaders[1]
        a,b=z[:,r],z[:,h]
        common=a[(a>0)&(b>0)]
        if key in 'ADG':
            if held[-1,j] or r not in leaders or min((a>0).sum(),(b>0).sum())==0:
                continue
            scale=hot[r] and hot[h]
            shared=2*len(common)>max((a>0).sum(),(b>0).sum())
        elif key in 'BEI':
            if not held[-1,j] or c[-1,r].round(12)>=c[-2,r].round(12):
                continue
            scale=hot[r]
            shared=not ((a.reshape(4,5).sum(1)>0)&(b.reshape(4,5).sum(1)<=0)).any()
        else:
            last=a[-5:].sum()
            if held[-1,j] or last<=max(0,a[-10:-5].sum()):
                continue
            scale=hot[r]
            need=last if key=='J' else np.rint(np.log(ratio[r]/limit[r])*1e12)
            shared=len(common)>=2 and np.sort(common)[-2:].sum()>=need
        if (key in 'GIJ' or scale) and (key in 'DEF' or shared):
            team[j]=False
            trace[j]=1
    return team
