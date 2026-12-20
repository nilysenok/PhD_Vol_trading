import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        if key in 'CFJ':
            order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
            out = order[(old&~p.base)[order]]
            add = order[(p.base&~old)[order]]
            for j,k in zip(add,out):
                if h[k] and (key=='J' or d['hour_k'][i-1,8,k]):
                    s[j] = k
                    trace[j] = 1
        return p.base
    team = old.copy()
    if key in 'CFJ':
        for j,k in s.items():
            if h[j] or (fills[-9:,j]>0).any():
                continue
            if key!='J' and not d['hour_k'][i-1,:,k].all():
                continue
            if key=='F' and d['hour_k'][i-1,8,j]:
                continue
            team[j],team[k] = False,True
            trace[j],trace[k] = 2,3
        s.clear()
    else:
        paid = s.setdefault('paid',np.zeros_like(old))
        paid |= (fills[-9:]>0).any(0)
        if key in 'AG':
            seen = s.setdefault('miss',{})
            for j,v in seen.items():
                if key=='A' and not old[j] and d['fresh'][i-1,j] and d['c'][i-1,j]>=v:
                    team[j],trace[j] = True,2
            for j in np.flatnonzero(old&~paid&~h&p.expired[-9:].any(0)):
                if j in seen:
                    continue
                u = 9*(i-1)+np.flatnonzero(p.expired[-9:,j])[0]
                cut = u-d['entry_delay']
                candidates = np.array([cut-1,cut])
                idx = candidates[(candidates+(candidates%9!=8)==cut)&(p.orders[candidates,j]>0)]
                assert len(idx)==1
                v = d['hour_c'].reshape(-1,len(old))[idx[0],j]
                assert np.isfinite(v)
                seen[j] = v
                team[j],trace[j] = False,1
        else:
            from daily3 import frame
            was = frame(d,i-1).first[:3]
            live = np.isin(np.arange(len(old)),p.first[:3])
            lost = p.base&old&~live&np.isin(np.arange(len(old)),was)
            if key in 'BI':
                lost &= ~paid&~h
            used = s.setdefault('spent',np.zeros_like(old))
            lost &= ~used
            used |= lost
            team[lost] = False
            trace[lost] = 1
            if key in 'BE':
                seq = p.first[(take(p)&~old)[p.first]][:lost.sum()]
                team[seq] = True
                trace[seq] = 2
    if (team!=old).any():
        return team
