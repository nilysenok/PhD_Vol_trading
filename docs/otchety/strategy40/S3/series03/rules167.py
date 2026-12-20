import numpy as np
from roles3 import drive
from night3 import bars


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in list('ABCDEF')+['okA','okB','okC']}
    pending = {}
    def step(p,state):
        i = p.day
        g,u = [z[0] for z in bars(d,i,i-1)]
        x,y = g.round(12),u.round(12)
        out = {}
        if p.meeting:
            pending.clear()
            for k in 'ABCDEF':
                current = p.previous[k]
                out[k] = p.target.copy()
                if p.init:
                    continue
                add = np.flatnonzero(p.target&~current)
                if k in 'AD':
                    for j in add[x[add]>0]:
                        pending[k,j] = -1,0.
                        out[k][j] = False
                        stats[k][i,j] = 1
                else:
                    for a,j in zip(np.flatnonzero(current&~p.target),add):
                        pause = x[a]*x[j]<0 if k in 'BE' else x[a]>0 and x[a]>x[j]
                        if pause:
                            pending[k,j] = a,0.
                            out[k][a],out[k][j] = True,False
                            stats[k][i,j] = 1
        else:
            for (k,j),(a,total) in list(pending.items()):
                if k=='A':
                    total += u[j]
                    pending[k,j] = a,total
                    resume = np.round(total,12)>0
                elif k=='B':
                    resume = x[j]>x[a] and y[j]>y[a]
                elif k=='C':
                    if y[a]>0:
                        del pending[k,j]
                    resume = y[a]<=0
                else:
                    resume = True
                if resume:
                    del pending[k,j]
                    w = out.setdefault(k,p.previous[k].copy())
                    if a>=0:
                        w[a] = False
                    w[j] = True
                    if k in 'ABC':
                        stats['ok'+k][i,j] = 1
        return out
    r,m = drive(d,'ABCDEF',step)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
