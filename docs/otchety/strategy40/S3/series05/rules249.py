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
    if 'done' in s:
        return
    from daily3 import frame
    q = frame(d,i-1)
    u = take(p)
    top = np.isin(np.arange(len(old)),p.first[:3])
    path = d['hour_k'][i-2:i].reshape(-1,len(old))[-10:]
    up = path[-1]&~path.all(0)
    grow = q.valid&top&(p.x>q.x)
    time = s.setdefault('time',np.zeros(len(old),int))
    wait = s.setdefault('wait',np.zeros_like(old))
    time[~path.all(0)] = 0
    if key in 'AG':
        time[~top] = 0
        wait &= top
        hit = wait&up
        wait[hit] = False
        wait |= grow&~old&(time==0)&~hit
    elif key in 'BI':
        hit = up&p.valid&~top
    elif key in 'CFJ':
        hit = up&grow
    else:
        hit = up
    for j in np.flatnonzero(hit&~old):
        time[j] = 9*(i-1)+np.flatnonzero(~path[:,j])[-1]
        trace[j] = 1
    ready = (time>0) if key not in 'DE' else (path[-1] if key=='D' else up)
    options = p.first[(u&~old&~h&ready)[p.first]]
    must = old.sum()==3
    droppable = old&~u&~h
    if key in 'CJ':
        droppable = old&~h&(fills[-9:]<0).any(0)
        must = True
    if not len(options) or (must and not droppable.any()):
        return
    team = old.copy()
    if must:
        ranking = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        loser = ranking[droppable[ranking]][-1]
        team[loser],trace[loser] = False,3
    j = options[0] if key in 'DEGIJ' else options[np.argmin(time[options])]
    team[j],trace[j] = True,2 if len(options)==1 else 4
    s['done'] = True
    return team
