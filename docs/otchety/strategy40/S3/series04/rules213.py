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
                if key=='F':
                    trace[q]=3
                    team[q]=True
                    break
                trace[q]=1
                if len(anchor)<2 or not d['fresh'][birth:i][:,[j,q]].all():
                    continue
                v=d['c'][birth:i,q].round(12)
                r=(v/anchor).round(12)
                ok=(r<r[0]).any()
                if ok:
                    if key=='A':
                        ok=r[-1]>=r[0]
                    elif key=='B':
                        z=1+np.flatnonzero((r[1:]<r[0])&(r[1:]<r[:-1]))[-1]
                        ok=r[-1]>r[-2] and v[-1]>v[z:-1].max()
                    else:
                        rise=np.diff(anchor)>0
                        ok=r[-1]<r[0] and ((np.diff(v)>0)&~rise).sum()>rise.sum()
                trace[q]=3 if ok else 2
                if ok:
                    team[q]=True
                    break
    if p.meeting or p.init or (team!=old).any():
        return team
