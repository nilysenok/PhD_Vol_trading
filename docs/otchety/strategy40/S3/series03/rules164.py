import numpy as np
from roles3 import drive


def collect(d):
    n = d['hh'].shape[1]
    memory = [[] for _ in range(n)]
    seen = np.zeros((n,n),bool)
    wins = seen.copy()
    marks = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','askedA','askedB')}
    def adjacent(seq,j):
        pos = np.flatnonzero(seq==j)
        return seq[pos[0]-1:pos[0]+2:2] if len(pos) and 0<pos[0]<len(seq)-1 else []
    def step(p,state):
        for j in np.flatnonzero(~p.active):
            memory[j].clear()
        seen[~p.active] = False
        wins[~p.active] = False
        wins[:] |= seen&p.valid[:,None]&p.valid[None,:]&(p.x[:,None]>p.x[None,:])
        if len(p.first):
            seen[p.active,p.first[0]] = True
        if not p.meeting:
            return {}
        i = p.day
        out = {k:p.target.copy() for k in 'ABCDEF'}
        if not p.init:
            for k in 'AD':
                for j in np.flatnonzero(p.target&~p.previous[k]):
                    if k=='A':
                        marks['askedA'][i,j] = 1
                        count = sum(tag==p.lead and roster.sum()==p.target.sum()==3
                                    and (p.target!=roster).any() for tag,roster in memory[j])
                        marks[k][i,j] = count
                        out[k][j] = count>0
                    else:
                        out[k][j] = bool(memory[j])
            for k in 'BE':
                old = p.first[p.previous[k][p.first]]
                incoming = p.first[(p.target&~p.previous[k])[p.first]]
                if not len(old) or p.target[old[-1]] or not len(incoming):
                    continue
                j = old[-1]
                before,after = adjacent(state['prior'],j),adjacent(p.first,j)
                allow = len(before)==len(after)==2
                if k=='B':
                    marks['askedB'][i,j] = 1
                    allow = allow and not np.isin(after,before).any()
                    marks[k][i,j] = allow
                if not allow:
                    out[k][j] = True
                    out[k][incoming[-1]] = False
            for k,score in [('C',wins.sum(1)),('F',p.active.astype(int))]:
                choice = p.first[np.argsort(-score[p.first],kind='stable')[:3]]
                out[k] = np.isin(np.arange(n),choice)&p.passed
                if k=='C':
                    marks[k][i,out[k]] = score[out[k]]
        for j in np.flatnonzero(p.target&p.active):
            memory[j].append((p.lead,p.target))
        state['prior'] = p.first
        return out
    r,m = drive(d,'ABCDEF',step)
    return r,m,marks


def schedule(d):
    return collect(d)[:2]
