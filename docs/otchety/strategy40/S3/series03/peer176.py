import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        if initial:
            return dict.fromkeys(trace,names)
        def leader(pool,v):
            order = sorted(pool,key=lambda z:-v[z])
            if not order or len(order)>1 and v[order[0]]==v[order[1]]:
                return -1
            return order[0]
        whole = set(p.price)
        a,b = whole&held['H'],whole-held['H']
        def update_key(k,j,success):
            trace[k][i,j] = 1 if success else 2
            if success:
                out[k] = names
        clean = len(names)==3 and leader(p.first,p.x)>=0 and (
            len(p.first)==3 or p.x[p.first[2]]>p.x[p.first[3]])
        lead = leader(whole,p.y)
        one,two = leader(a,p.y),leader(b,p.y)
        yesterday = s.pop('day',None)
        if clean and len(a)==3 and len(b)>=3 and min(lead,one,two)>=0:
            if yesterday and (a,b)==yesterday[:2]:
                update_key('B',lead,one!=yesterday[2] and two!=yesterday[3])
                update_key('E',lead,lead!=yesterday[4])
            s['day'] = a,b,one,two,lead
        if not clean or not now or lead<0 or lead!=leader(whole,p.x):
            return out
        v = {j:np.round(d['hh'][i-6,j],12) for j in whole}
        groups = [[j for j in whole-{lead} if d['k'][i-6,j]==q] for q in (True,False)]
        if all(groups) and all(z>0 and np.isfinite(z) for z in v.values()):
            delta = {j:np.round(p.x[j]-v[j],12) for j in whole}
            def beats(group):
                return delta[lead]>np.round(np.median([delta[j] for j in group]),12)
            update_key('A',lead,all(map(beats,groups)))
            update_key('D',lead,beats(whole-{lead}))
        if len(a)==3 and b:
            speed = {j:p.close[j]/d['c'][i-6,j] for j in b}
            median = np.median(list(speed.values()))
            q = {j:np.round(speed[j]/median,12) for j in b}
            update_key('C',lead,lead==leader(b,p.x)==leader(b,q))
            update_key('F',lead,True)
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
