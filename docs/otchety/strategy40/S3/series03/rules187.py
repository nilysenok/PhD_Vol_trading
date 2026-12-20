import numpy as np
from daily3 import take

LIVE = 'B'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    o = d['hour_o'][i-1,0].round(12)
    c = d['c'][i-2:i].round(12)
    seen = d['fresh'][i-2:i].all(0)&np.isfinite(o)
    causes = seen*((o>c[0]).astype(int)+2*(c[1]>o))
    single = np.isin(causes,(1,2))
    if key=='E':
        return p.base if p.meeting else None
    if key in 'AD':
        if p.meeting:
            hold = p.base&~old&p.active&single
            s['wait'] = hold*causes
            trace[hold] = 1
            return p.base&~hold
        prior = s.setdefault('wait',np.zeros(17,int))
        prior[~d['hour_k'][i-1].all(0)] = 0
        yes = single&(prior>0)&((causes!=prior) if key=='A' else (causes==prior))
        if yes.any():
            prior[yes] = 0
            trace[yes] = 2
            return old|yes
    elif key=='B':
        for j,(y,source,b) in list(s.items()):
            if seen[y] and not (source&causes[y]):
                del s[j]
        if p.meeting:
            out = p.base.copy()
            for j in np.flatnonzero(p.base&~old):
                if j in s:
                    b = s[j][2]
                    sales = np.flatnonzero(fills[b:,j]<0)
                    op = d['hour_o'][:i].reshape(-1,17)
                    if len(sales) and np.round(np.log(op[b+sales[0],j]/op[b,j])-.001,10)<0:
                        out[j] = False
                        trace[j] = 3
                    else:
                        del s[j]
            for j,y in zip(np.flatnonzero(old&h&~out),np.flatnonzero(out&~old)):
                if single[y]:
                    s[j] = y,causes[y],np.flatnonzero(fills[:,j]>0)[-1]
                    trace[j] = 4
            return out
    else:
        if p.meeting:
            s.clear()
            if p.base.sum()<3:
                return p.base
            keep = np.isin(np.arange(17),p.first[p.base[p.first]][:2])
            s.update(src=causes*(p.valid&p.passed&p.active&single&~keep),
                     off=np.zeros(17,bool),yes=np.zeros(17,bool))
            return keep
        if s:
            s['off'] |= ~p.active&d['fresh'][i-1]
            ok = (s['src']>0)&s['off']&p.active&single
            if key=='C':
                ok &= causes!=s['src']
            s['yes'] |= ok
            if s['yes'].sum()>=2:
                choose = p.first[(s['yes']&p.passed&p.active)[p.first]]
                if len(choose):
                    j = choose[0]
                    trace[j] = 5
                    s.clear()
                    return old|(np.arange(17)==j)
