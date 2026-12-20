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
            idx=np.r_[owners,j]
            allow=False
            if i-start>=2 and d['fresh'][start:i][:,idx].all():
                s0=d['c'][start:i][:,idx].round(12)
                high=s0[-1]>s0[:-1].max(0)
                if key=='A':
                    allow=high[-1] and not high[:-1].any()
                else:
                    changes=np.log(s0[1:]/s0[:-1])
                    pair=changes[:,:2].mean(1)
                    target=changes[:,2]
                    down=pair.round(10)<0
                    if key=='C':
                        together=np.flatnonzero(down&(target.round(10)<0))
                        if len(together):
                            allow=np.round(target[together[-1]+1:].sum(),10)>np.round(-target[together].sum(),10)
                    elif key=='F' or down.any():
                        u=0 if key=='F' else np.flatnonzero(down)[-1]+1
                        allow=np.round(target[u:].sum(),10)>max(0,np.round(pair[u:].sum(),10))
            trace[j]=1 if allow else 2
            team[j]=allow
    if p.meeting or p.init or (team!=old).any():
        return team
