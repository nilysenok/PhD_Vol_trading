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
    team=np.zeros_like(old)
    if key in 'DE':
        team[rank[:1 if key=='D' else 2]]=True
    elif not active.any():
        team[rank[:1]]=True
    else:
        team=active.copy()
        assert team.sum()<=2
        if team.sum()==1:
            j=np.flatnonzero(team)[0]
            birth=np.flatnonzero(fills[:,j]>0)[-1]//9
            anchor=d['c'][birth:i,j].round(12)
            for q in rank:
                if q==j:
                    continue
                trace[q]=1
                if len(anchor)<2 or not d['fresh'][birth:i][:,[j,q]].all():
                    continue
                v=d['c'][birth:i,q].round(12)
                if key=='C':
                    ok=v[-1]>=v[0] and (v<v[0]).any()
                else:
                    changes=np.log(v[1:]/v[:-1])
                    if key=='A':
                        changes=changes[anchor[1:]<anchor[:-1]]
                    elif key=='B':
                        changes=changes[anchor[1:]<=np.maximum.accumulate(anchor)[:-1]]
                    ok=np.round(changes.sum(),10)>0
                trace[q]=3 if ok else 2
                if ok:
                    team[q]=True
                    break
    if p.meeting or p.init or (team!=old).any():
        return team
