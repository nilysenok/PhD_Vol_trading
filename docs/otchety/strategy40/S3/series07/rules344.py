import numpy as np

LIVE = "ABCDEFGIJ"


def submerged(path):
    x=np.r_[0,path.cumsum()]
    return (np.maximum.accumulate(x)[-5:]>x[-5:]).all()


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    peers=held[-1]&p.base
    if i<64 or not d['row'][i-64:i].all() or not peers.any():
        return team
    b=d['price_h'][i-63:i]
    days=np.argsort(b,kind='stable')[:5]
    c=d['c'][i-64:i]
    ok=(d['fresh'][i-64:i]&np.isfinite(c)&(c>0)).all(0)
    if key in 'BEI' and not ok[peers].all():
        return team
    for j in np.flatnonzero(team&ok&~held[-1]&d['k'][i-1]):
        group=np.r_[j,np.flatnonzero(peers)]
        group=group if key in 'BEI' else group[:1]
        x=np.rint(np.log(c[1:,group]/c[:-1,group])*1.e12).astype(np.int64)
        if key in 'ADG':
            ban=key=='G' or submerged(b if key=='A' else x[:,0])
        elif key in 'BEI':
            fall=x[-20:].reshape(4,5,-1).sum(1)<0
            active=fall[:,:1] if key=='E' else fall[:,1:] if key=='I' else fall
            ban=active.all(1).sum()>=2
        else:
            ban=b[days[-1]]<0 and (key=='J' or
                    (x[:,0].sum() if key=='F' else x[days,0].sum())<=0)
        if ban:
            team[j]=False
            trace[j]=1
    return team
