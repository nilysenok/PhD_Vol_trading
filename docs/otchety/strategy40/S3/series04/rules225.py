import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='E':
        import rules190
        return rules190.decide(d,p,'D',s,old,held,fills,np.zeros_like(trace))
    if key in 'BF':
        pair = s.setdefault('matches',{})
        team = p.base.copy()
        for j in list(pair):
            q = pair[j]
            y = q['other']
            if q['returned'] and (not team[j] or (fills[-9:,j]>0).any()):
                del pair[j]
                continue
            if not q['returned']:
                q['sold'] |= (fills[-9:,j]<0).any()
                if q['buy']<0:
                    if (fills[-9:,y]>0).any():
                        q['buy'] = i-1
                    elif not p.base[y] or team[j]:
                        del pair[j]
                        continue
                if team[j] and not q['sold']:
                    del pair[j]
                    continue
                q['returned'] = bool(team[j])
            if 0<=q['buy']<i-1:
                xy = d['hh'][i-2:i,[j,y]].round(12)
                if (d['fresh'][i-2:i,[j,y]].all() and np.isfinite(xy).all()
                        and (xy>0).all() and xy[0,0]<=xy[0,1] and xy[1,0]>xy[1,1]):
                    q['passed'] = True
            if q['returned']:
                team[j] = key=='B' and q['passed']
                trace[j] = 3 if team[j] else 4
            else:
                trace[j] = 5 if q['buy']>=0 else 6
        lost = np.flatnonzero(p.prev&~p.base)
        new = np.flatnonzero(p.base&~p.prev)
        if len(lost)==len(new)==1 and h[lost[0]]:
            pair[lost[0]] = dict(other=new[0],buy=-1,sold=False,returned=False,passed=False)
            trace[lost[0]] = 6
        return team if p.meeting or np.any(old!=team) else None
    held_before = s.setdefault('appeared',np.zeros(17,bool))
    held_before |= (fills[-9:]>0).any(0)
    held_before &= p.base&p.prev
    partial = s.setdefault('partial',np.zeros(17,bool))
    partial[(fills[-9:]!=0).any(0)] = False
    live = old&h&d['hour_k'][i-1,8]
    out = old&~p.base
    keep = out&live
    for j in np.flatnonzero(keep&p.prev):
        t = np.flatnonzero(fills[:,j]>0)[-1]
        paid = d['hour_o'][t//9,t%9,j].round(12)
        keep[j] = d['fresh'][i-1,j] and d['c'][i-1,j].round(12)>paid
    trace[keep] = 5
    if key=='A':
        cut = keep&p.prev&~partial
        trace[cut] = 1
        partial |= cut
    if key=='C' and (old&h&~p.prev).any():
        trace[held_before] = 3
    if p.meeting or (out&~keep).any():
        team = keep|(live&p.base)
        free = np.flatnonzero(p.base&~team)
        rank = np.where(p.valid,p.x,-np.inf)
        order = np.argsort(-rank[free],kind='stable')
        team[free[order[:3-team.sum()]]] = True
        return team
    return keep|(old&p.base) if out.any() else None


def size(g,x,key,lag):
    from firstSize4 import schedule
    pick = (x['reasons']==3).repeat(9,axis=0)
    if key=='B':
        for t,j in np.argwhere(x['fills']>0):
            if pick[t,j]:
                pick[t+1:9*(t//9+1),j] = False
    return schedule(g,x,key,lag,pick)
