import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.raw=key
    state=s.setdefault('cycle',{})
    p.anchor=s.setdefault('anchor',{})
    p.taken=False
    for j in list(p.anchor):
        if not p.base[j] or not d['hour_k'][p.day-1,:,j].all():
            del p.anchor[j]
    policy='ABCABCGIJ'['ABCDEFGIJ'.index(key)]
    ordered=dict(sorted(state.items()))
    s['cycle']=ordered
    out=apply(d,p,policy,ordered,old,held,fills,trace,entry,recover)
    if key=='A':
        for j in np.flatnonzero(trace==3):
            assert ordered.pop(j) is None and j not in p.anchor
            p.anchor[j]=d['c'][p.day-1,j].round(12)
    return out


from rules298 import placed
from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t=buy//9
    if key=='C':
        if p.lead is not None and frame(d,i).lead!=p.lead and p.valid[j] and p.x[j]<p.x[p.lead]:
            return [p.lead,False]
        return
    if not d['fresh'][i,j]:
        return
    close=d['c'][i,j].round(12)
    path=d['c'][t:i,j][d['fresh'][t:i,j]].round(12)
    if key=='A':
        if j in p.anchor:
            if close<p.anchor[j]:
                return False
            return
        u=placed(d,p,j,buy)
        q=d['hour_c'][u//9,u%9,j].round(12)
        if i>t and d['fresh'][i-1,j] and path[-1]>q>=close:
            return path.max()
    else:
        team=held[-1].astype(bool)
        if team.sum()!=3 or not d['fresh'][i-1:i+1,team].all():
            return
        if not (d['c'][i,team].round(12)<d['c'][i-1,team].round(12)).all():
            return
        above=path[path>d['hour_o'][t,buy%9,j].round(12)]
        if len(above) and close<above[-1]:
            return path.max()


def recover(d,p,key,j,sale,level):
    if key=='C':
        q,failed=level
        if not failed and p.valid[j] and p.valid[q] and p.x[j]>p.x[q]:
            level[1]=p.raw=='C'
            return p.y[j]>p.y[q]
        return False
    if level is False or not d['fresh'][p.day-1,j]:
        return False
    if d['c'][p.day-1,j].round(12)<=level:
        return False
    if p.raw=='B' and p.taken:
        return False
    p.taken=True
    return True
