import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key in 'DE':
        return p.base if p.meeting else None
    weak = s.setdefault('weak',np.zeros(17,bool))
    debt = s.setdefault('debt',np.zeros(17))
    pending = s.setdefault('waiting',np.zeros(17,int))
    entry = s.setdefault('position',{})
    op = d['hour_o'].reshape(-1,17).round(12)
    if key=='F':
        for j in np.flatnonzero(pending):
            seen = np.r_[d['hour_k'][i-2,8,j],d['hour_k'][i-1,:,j]]
            live = (pending[j]==2)|(p.prev[j]&np.maximum.accumulate(seen))
            if (live&~seen).any():
                pending[j] = 0
            elif live.any():
                pending[j] = 2
    was,amount = weak.copy(),debt.copy()
    for j,rec in entry.items():
        if rec['add']==i-1:
            u = 9*(i-1)+d['lag'][0]-1
            if np.isfinite(op[u,j]) and held[u,j] and not (fills[9*(i-1):u+1,j]<0).any():
                rec['up'] = op[u,j]
    for a,j in np.argwhere(fills[-9:]!=0):
        t = 9*(i-1)+a
        if fills[t,j]==1:
            entry[j] = dict(t=t,half=was[j],target=amount[j],add=-1,up=None)
        else:
            rec = entry.pop(j)
            start = op[rec['t'],j]
            end = op[t,j]
            w = .5 if rec['half'] else 1.
            cash = w*np.log(end/start)-.001*w
            if rec['up'] is not None:
                cash += .5*np.log(end/rec['up'])-.0005
            weak[j] = end<start
            debt[j] = max(0.,-np.round(cash,10))
            if key=='F' and weak[j]:
                pending[j] = 1
    if key=='F':
        trace[pending>0] = 4
        team = p.base&(pending==0)
        return team if p.meeting or np.any(old!=team) else None
    trace[weak] = 3
    for j in np.flatnonzero(h&p.base&old&d['hour_k'][i-1,8]):
        rec = entry[j]
        if not rec['half'] or rec['add']!=-1:
            continue
        t = rec['t']
        c = d['c'][i-1,j].round(12)
        high = d['fresh'][i-1,j]
        if key=='A':
            px = d['c'][t//9:i-1,j][d['fresh'][t//9:i-1,j]].round(12)
            ok = high and c>op[t,j] and np.all(px<c)
        elif key=='B':
            others = held[t].astype(bool)
            others[j] = False
            ok = (fills[t+1:,others]<0).any()
        else:
            ok = high and np.round(.5*np.log(c/op[t,j])-.00025,10)>=rec['target']
        if ok:
            trace[j] = 2
            rec['add'] = i
    return p.base if p.meeting else None


def size(g,x,key,lag):
    from firstSize4 import schedule
    small = np.isin(x['reasons'],[2,3]).repeat(9,axis=0)
    if key=='E':
        small[:] = True
    return schedule(g,x,key,lag,small)
