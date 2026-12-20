import numpy as np
from daily3 import take

def day(d,held,fills):
    i = len(held)//9-1
    o,c,pay = [d['hour_'+k][i] for k in ('o','c','div')]
    charge = .0005*np.count_nonzero(fills[-9:])
    net = -charge
    for j in np.flatnonzero(held[-10:].any(0)):
        v = np.flatnonzero(np.isfinite(o[:,j]))
        if not len(v):
            continue
        bought = held[-9:,j][v]
        before = np.r_[held[-10,j],bought[:-1]]
        if before[0]:
            earlier = d['hour_c'][:i,:,j].ravel()
            prev = earlier[np.flatnonzero(np.isfinite(earlier))[-1]]
        else:
            prev = o[v[0],j]
        net += np.log((o[v,j]+pay[v,j])/np.r_[prev,c[v[:-1],j]])@before
        net += np.log(c[v,j]/o[v,j])@bought
    return net,charge

LIVE = 'ABCDE'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='F':
        if p.meeting:
            last = s.get('last',0)
            s['last'] = i
            if (d['previous'][last]==3).any():
                trace[p.lead] = 4
            else:
                return p.base
        return None
    if key in 'BE':
        if not p.meeting:
            return None
        proposal = p.base.copy()
        for j,y in zip(np.flatnonzero(old&~p.base),np.flatnonzero(p.base&~old)):
            if h[j] and p.active[j] and p.active[y]:
                episode = d['hour_k'][:i,:,y].reshape(-1)
                off = np.flatnonzero(~episode)
                t = off[-1]+1 if len(off) else 0
                seen = ((p.orders if key=='B' else fills)[t:,y]>0).any()
                trace[y] = 2 if seen else 1
                if seen:
                    proposal[j],proposal[y] = True,False
        return proposal
    if 'watch' in s:
        income,cost = day(d,held,fills)
        s['net'] += income
        if key in 'AD':
            if 'price' not in s:
                sold = (fills[-9:]<0).any(0)&s['watch']
                if sold.any():
                    s['price'] = cost if key=='A' else 0.
                else:
                    s.clear()
            if 'price' in s:
                if np.round(s['net']-s['price'],10)>0:
                    s.clear()
                else:
                    if p.meeting:
                        trace[p.lead] = 5
                    return None
        elif p.meeting:
            loss = np.round(s['net'],10)<0
            s.clear()
            if loss:
                trace[p.lead] = 3
                return None
    if p.meeting:
        remove = old&~p.base
        watch = remove&h&p.active
        if (key=='C' and remove.any() and (p.base&~old).any()) or (key!='C' and watch.any()):
            s.update(watch=watch,net=0.)
        return p.base
