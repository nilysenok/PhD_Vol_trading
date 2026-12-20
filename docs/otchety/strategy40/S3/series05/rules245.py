import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    from daily3 import frame
    if 'date' not in s:
        s['date'] = i-2 if frame(d,i-1).lead is not None else None
    start = s['date']
    if p.lead is not None:
        s['date'] = i-1
    if p.meeting:
        team = p.base.copy()
        new = team&~old
        s.update(leader=p.lead,watch=new.copy(),x=p.x.copy(),previous=np.full(len(old),p.x[p.lead] if p.lead is not None else 0))
        if p.lead is None:
            return team
        if key in 'ADG' and start is not None:
            for j in np.flatnonzero(new):
                if not d['fresh'][start,j] or not p.valid[j]:
                    continue
                c = d['c'][start:i,j][d['fresh'][start:i,j]]
                steps = np.diff(c)
                deny = {'A':np.sign(steps).sum()<=0,'D':c[-1]<=c[0],'G':steps[-1]<=0}
                if deny[key]:
                    team[j],trace[j] = False,1
        return team
    lead = s.get('leader')
    if lead is None or key in 'ADG':
        return
    eligible = s['watch']
    eligible &= ~h&~(fills[-9:]>0).any(0)
    if key in 'BEI':
        if key!='E' and (not len(p.price) or p.price[0]==lead or p.pace[0]==lead):
            return
        s['leader'] = None
        if not eligible.any():
            return
        order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        j = order[eligible[order]][-1]
        path = d['hour_k'][i-2:i].reshape(-1,len(old))[-10:]
        ok = ~old&p.passed&path[-1]
        if key!='I':
            ok &= ~path.all(0)
        add = p.first[ok[p.first]][:1]
        team = old.copy()
        team[j],trace[j] = False,2
        team[add],trace[add] = True,3
        return team
    team = old.copy()
    eligible[lead] = False
    for j in np.flatnonzero(eligible):
        if key=='F':
            remove = len(p.price) and p.price[0]!=lead
        else:
            if not (p.valid[j] and p.valid[lead]):
                continue
            past = s['x'][j]
            earlier = (past,-j)<(s['previous'][j],-lead)
            now = (p.x[j],-j)>(p.x[lead],-lead)
            remove = earlier and now and (key=='C' or p.x[j]>past)
            s['x'][j],s['previous'][j] = p.x[j],p.x[lead]
        if remove:
            team[j],eligible[j],trace[j] = False,False,4
    if (team!=old).any():
        return team
