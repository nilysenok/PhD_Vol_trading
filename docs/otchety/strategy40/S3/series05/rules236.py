import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if not s:
        init = (i-1)*old.astype(int)
        s.update(h=init,m=init,u=init,ok=np.zeros_like(old))
    month = d['month'][i]!=d['month'][i-1]
    if not month and not p.meeting:
        return
    def age(q,yes):
        return np.where(yes,np.where(s[q]>0,s[q],i),0)
    hday = age('h',p.base)
    mday = age('m',take(p)) if month else s['m']
    both = (hday>0)&(mday>0)
    union = (hday+mday)>0
    early = age('u',union)
    s.update(h=hday,m=mday,u=early,ok=union&(s['ok']|(both&(early<i))))
    trace[early==i] = 1
    trace[both] = 2
    if key=='D':
        return mday>0
    if key=='E':
        return both
    x = np.where(p.valid,p.x,-np.inf)
    rank = lambda j:(-x[j],j)
    if key in 'CJ':
        team = both.copy() if key=='C' else np.zeros_like(old)
        lanes = [sorted(np.flatnonzero(date),key=lambda j:(date[j],rank(j)))
                 for date in (hday,mday)]
        while team.sum()<3 and (union&~team).any():
            for lane in lanes:
                for j in lane:
                    if not team[j] and team.sum()<3:
                        team[j] = True
                        break
        return team
    allowed = union.copy()
    if key in 'BI':
        allowed &= (early==i)|both|(s['ok']&(key=='I'))
        trace[union&~allowed] = 3
    if key in 'FG':
        score = lambda j:(-early[j] if key=='F' else 0,rank(j))
    else:
        score = lambda j:(early[j],not old[j],rank(j))
    return np.isin(np.arange(len(old)),sorted(np.flatnonzero(allowed),key=score)[:3])
