import numpy as np


LIVE = 'ABCDEF'


def stream(d,held,fills,j):
    n = len(held)
    op,c,pay = (d['hour_'+k][:n//9,:,j].reshape(-1) for k in ('o','c','div'))
    u = np.flatnonzero(np.isfinite(op))
    active = held[u,j].astype(float)
    earlier = np.r_[0.,active[:-1]]
    night = np.r_[False,u[1:]//9!=u[:-1]//9]
    move = np.r_[0.,np.log(op[u[1:]]/c[u[:-1]])]*earlier
    gap = move*night
    day = move*(~night)+np.log(c[u]/op[u])*active
    amount = np.log1p(pay[u]/op[u])*earlier
    fees = .0005*np.abs(fills[u,j])
    return u,gap,day,amount,fees


def decide(d,p,key,s,old,held,fills,trace):
    if not p.meeting:
        return None
    if p.init:
        s.update(begin=np.full(len(old),9*p.day),tries=np.zeros(len(old),int))
        return p.base
    target = p.base.copy()
    if key in 'BE':
        for j in np.flatnonzero(target&~p.prev&~held[-1]):
            if not (fills[:,j]<0).any():
                continue
            t,g,u,v,c = stream(d,held,fills,j)
            budget = u-c if key=='B' else u+g+v-c
            if round(float(budget.sum()-.001*s['tries'][j]),10)>=.001:
                s['tries'][j] += 1
                trace[j] = 1
            else:
                target[j] = False
                trace[j] = 2
    else:
        for j,new in zip(np.flatnonzero(old&~p.base),np.flatnonzero(p.base&~old)):
            if not (held[-1,j] and p.active[j]):
                continue
            t,g,u,v,c = stream(d,held,fills,j)
            net = g+u+v-c
            if key in 'AD':
                share = g-c if key=='A' else net
                ok = round(float(share[t>=s['begin'][j]].sum()),10)>=.001
            else:
                start = np.flatnonzero(fills[:,j]>0)[-1]
                if key=='C':
                    loss = np.flatnonzero((t>=start)&(g.round(10)<0))
                    ok = not len(loss) or round(float(net[loss[-1]:].sum()),10)>=0
                else:
                    perday = np.bincount(t[t>=start]//9,weights=net[t>=start])
                    loss = np.flatnonzero(perday.round(10)<0)
                    ok = not len(loss) or round(float(perday[loss[-1]:].sum()),10)>=0
                if not len(loss):
                    trace[j] = 3
                    continue
            trace[j] = 1 if ok else 2
            if not ok:
                target[j],target[new] = True,False
    s['begin'][target&~old] = 9*p.day
    return target
