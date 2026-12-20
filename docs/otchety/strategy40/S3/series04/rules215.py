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
    team=p.base.copy()
    if key=='D':
        team[rank[2:]]=False
    elif key in 'AE':
        if p.init or p.meeting:
            group=rank[~h[rank]&d['hour_k'][i-1,8,rank]]
            s['wait']=group if len(group)>=2 else []
            if len(group)>=2:
                trace[group[0]]=1
        elif len(s['wait']):
            j=s['wait'][0]
            if held[-10:,j].all() and np.isfinite(d['hour_c'][i-1,:,j]).all():
                if key=='E' or d['hour_c'][i-1,-1,j].round(12)>d['hour_o'][i-1,0,j].round(12):
                    trace[j]=3
                    s['wait']=[]
        if len(s['wait']):
            team[s['wait'][1:]]=False
            trace[s['wait'][1:]]=2
    elif active.sum()==2 and team.sum()==3:
        pair=np.flatnonzero(active)
        b,z=[np.flatnonzero(fills[:,q]>0)[-1] for q in pair]
        if b==z:
            target=team&~active
            if key=='B':
                paid=d['hour_o'][b//9,b%9,pair].round(12)
                marks=d['c'][i-1,pair].round(12)
                ready=d['fresh'][i-1,pair].all() and np.round(np.log(marks/paid).sum(),10)>.001
            else:
                c=d['hour_c'][b//9+1:i][:,:,pair]
                o=d['hour_o'][b//9+1:i][:,0,pair]
                ok=np.isfinite(c).all((1,2))
                if key=='C':
                    ok &= (c[:,-1].round(12)-o.round(12)).prod(axis=1)<0
                ready=ok.any()
            trace[target]=3 if ready else 2
            team[target]=ready
    if p.meeting or p.init or (team!=old).any():
        return team
