import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        alive = p.valid&p.active
        good = p.valid&p.passed
        count = int(alive.sum())
        if p.init:
            s.update(last=alive,prior=good,wide=count if p.lead is not None else None)
            return dict.fromkeys(stats,p.target)
        before = int(s['last'].sum())
        if p.meeting:
            for key,base in [('A',s['wide']),('D',before)]:
                ok = s['wide'] is None or count<base
                stats[key][i,p.lead] = 1 if ok else 2
                if ok:
                    out[key] = p.target
            s['wide'] = count
        drop = count<9<=before
        for key in 'BE':
            if drop:
                idx = p.first[(good&alive&p.previous[key])[p.first]][:1]
                s[key] = [idx,count,np.zeros_like(alive),0]
                out[key] = np.isin(np.arange(17),idx)
                stats[key][i,0] = 3
            elif key in s:
                idx,level,seen,old = s[key]
                seen |= alive&~s['last']
                quota = min(2,seen.sum() if key=='B' else count-level)
                if quota>old:
                    choices = p.first[p.target[p.first]&~np.isin(p.first,idx)]
                    out[key] = np.isin(np.arange(17),np.r_[idx,choices[:quota]])
                    stats[key][i,0] = quota
                    s[key][-1] = quota
                    if quota==2:
                        del s[key]
            elif p.meeting:
                out[key] = p.target
        for key in 'CF':
            if good.sum()<s['prior'].sum():
                s[key] = True
            if key in s:
                winners = np.flatnonzero(good&(p.x==1))
                if len(winners):
                    j = winners[0]
                    prev = np.round(d['hh'][i-2,j],12)
                    if key=='F' or (len(winners)==1 and d['fresh'][i-2,j] and 0<prev<1):
                        out[key] = p.target
                        del s[key]
                        stats[key][i,j] = 1
            elif p.meeting:
                out[key] = p.target
        s.update(last=alive,prior=good)
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
