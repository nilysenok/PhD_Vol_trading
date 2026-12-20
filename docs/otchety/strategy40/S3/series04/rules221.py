import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key in 'BDF':
        return p.base if p.meeting else None
    if key=='E':
        import rules190
        return rules190.decide(d,p,'D',s,old,held,fills,np.zeros_like(trace))
    live = h & old & d['hour_k'][i-1,8]
    out = old & ~p.base
    pool = np.flatnonzero(p.base)
    order = pool[np.argsort(-np.where(p.valid,p.x,-np.inf)[pool],kind='stable')]
    def complete(team):
        rest = order[~team[order]]
        team[rest[:3-team.sum()]] = True
        return team
    if key=='C':
        recent = live&out&p.prev
        falling = d['fresh'][i-1]&(d['c'][i-1].round(12)<d['c'][i-2].round(12))
        stay = out&live&(recent|~falling)
        trace[recent] = 1
        trace[stay&~recent] = 4
        if p.meeting or (out&~stay).any():
            return complete(stay|(live&p.base))
        return (stay|(old&p.base)) if out.any() else None
    small = s.setdefault('small',np.zeros(17,bool))
    small[(fills[-9:]!=0).any(0)] = False
    if 'pair' in s:
        j,y,stage = s['pair']
        if stage==0:
            small[j] = live[j] and np.isfinite(d['hour_o'][i-1,d['lag'][1]-1,j])
        else:
            if stage==1 and (fills[-9:,y]>0).any():
                stage = 2
                small[y] = h[y]
        if small[j] and live[j] and out[j] and p.base[y]:
            s['pair'] = j,y,max(1,stage)
            trace[j] = 4
            trace[y] = 3 if stage<2 else 5
            team = live&p.base
            team[[j,y]] = True
            return complete(team)
        del s['pair']
        return p.base
    if not p.meeting:
        return None
    left = np.flatnonzero(live&out&~small)
    join = order[~old[order]&d['hour_k'][i-1,8,order]]
    if len(left) and len(join) and h.sum()<3:
        trace[left[0]] = 1
        s['pair'] = left[0],join[0],0
        return old
    return p.base


def size(g,x,key,lag):
    from firstSize4 import schedule
    half = np.zeros_like(g['k'])
    if key=='F':
        half[:] = True
    if key=='A':
        for d,j in np.argwhere(x['reasons']==3):
            u = np.flatnonzero(x['fills'][9*d:9*d+9,j]>0)
            if len(u):
                half[d*9+u[0],j] = True
    if key=='B':
        k,r = g['k'],g['right']
        start = r&~np.roll(r,1,axis=0)
        on = k&~np.roll(k,1,axis=0)
        idx = np.arange(len(k))[:,None]
        latest = np.maximum.accumulate(np.where(on,idx,-1),axis=0)
        old = latest < np.maximum.accumulate(np.where(start,idx,-1),axis=0)
        t,j = np.nonzero(x['orders']>0)
        at = t+lag[0]+(t%9!=8)
        use = at<len(half)
        half[at[use],j[use]] = old[t[use],j[use]]
        # When k switches off, an exit order persists until the position is flat.
        for t,j in np.argwhere(on&x['held']):
            entry = np.flatnonzero(x['fills'][:t+1,j]>0)[-1]
            assert t==entry or (x['orders'][entry:t,j]<0).any()
    return schedule(g,x,key,lag,half)
