import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    h = held[-1].astype(bool)
    if p.init or p.meeting:
        options=np.flatnonzero(p.base)
        s['order']=options[np.argsort(-p.x[options],kind='stable')]
    rank=s['order']
    active=h & old & p.base
    if p.init or p.meeting:
        s['meeting']=i
    if key=='D':
        team=np.isin(np.arange(len(old)),rank[:2])
    else:
        team=active.copy()
        left=rank[~team[rank]]
        if active.sum()<2:
            team[left[:2-active.sum()]]=True
        elif active.sum()==2 and len(left) and key!='E':
            j=left[0]
            owners=np.flatnonzero(active)
            b=np.array([np.flatnonzero(fills[:,q]>0)[-1] for q in owners])
            start=b.max()//9
            if key=='B':
                seen=d['fresh'][start:i][:,owners].all(1)
                steps=np.diff(d['c'][start:i][:,owners].round(12),axis=0)
                allow=((steps[:,0]*steps[:,1]<0)&seen[1:]&seen[:-1]).any()
            else:
                v=d['hour_k'][:i,:,j].ravel()
                changes=np.flatnonzero(~v[:-1]&v[1:])+1
                allow=bool(v[-1] and len(changes))
                if allow:
                    t=changes[-1]
                    allow=(t>=b.max() if key=='A' else (t//9!=b//9).all() if key=='C' else t//9>=s['meeting'])
            trace[j]=1 if allow else 2
            team[j]=allow
    if p.meeting or p.init or (team!=old).any():
        return team
