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
        return p.base
    if 'history' not in s:
        window = np.full((126,len(old)),np.nan)
        for j in range(len(old)):
            rows = np.flatnonzero(d['fresh'][:i-1,j])
            bars = d['hour_o'][rows,:,j]
            good = np.isfinite(bars)&(bars>0)
            obs = bars[np.arange(len(rows)),good.argmax(1)][good.any(1)][-126:]
            if len(obs):
                window[-len(obs):,j] = obs
        s['history'] = window
    window = s['history']
    o = d['hour_o'][i-1]
    good = np.isfinite(o)&(o>0)
    valid = d['fresh'][i-1]&good.any(0)
    op = np.where(valid,o[np.argmax(good,axis=0),np.arange(len(old))],np.nan)
    window[:-1,valid] = window[1:,valid]
    window[-1,valid] = op[valid]
    morning = (op/window.max(0)).round(12)
    pool = np.flatnonzero(np.isfinite(morning))
    lead = pool[np.argsort(-morning[pool],kind='stable')[:3]]
    r = np.isin(np.arange(len(old)),lead)
    u = take(p)
    top = np.isin(np.arange(len(old)),p.first[:3])
    if key=='D':
        return r&p.passed
    if key=='E':
        return u
    if key=='F':
        return u&r
    if key in 'AG':
        a = s.setdefault('m',np.zeros_like(old))
        b = s.setdefault('e',np.zeros_like(old))
        seen = s.setdefault('pairs',np.zeros_like(old))
        hit = (r&b)|(top&a)|(r&top&(key=='G'))
        a |= r
        b |= top
        new = hit&~seen
        seen |= hit
        trace[new] = 1
        grant = new&p.valid&p.passed&~old
        if not grant.any():
            return
        order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        j = order[grant[order]][0]
        team = np.zeros_like(old)
        team[order[old[order]][:2]] = True
        team[j] = True
        trace[j] = 2
        return team
    if key in 'BI':
        prev = s.setdefault('check',np.full(len(old),np.nan))
        value = op if key=='B' else d['c'][i-1]
        result = u&valid&(value>prev)
        prev[top&valid] = value[top&valid]
        trace[result] = 2
        return result
    memory = s.setdefault('leaders',np.zeros_like(old))
    memory &= old&(key=='C')
    memory[lead[:1]] = old[lead[:1]]
    team = memory&~top&p.passed&p.valid
    trace[team] = 3
    more = p.first[u[p.first]]
    team[more[:3-team.sum()]] = True
    memory &= team
    return team
