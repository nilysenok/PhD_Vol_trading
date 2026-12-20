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
        team = p.base.copy()
        same = p.prev&team
        if p.prev.sum()!=3 or team.sum()!=3 or same.sum()!=1:
            return team
        shared = np.flatnonzero(same)[0]
        new = p.first[(team&~same)[p.first]]
        gone = np.flatnonzero(p.prev&~same)
        trace[new] = 1
        if key in 'BFI':
            def time(j):
                seq = np.flatnonzero(fills[:,j]>0)
                if not len(seq):
                    return np.inf
                return seq[-1] if key=='I' else -seq[-1]
            for j,k in zip(new,sorted(gone,key=time)):
                if h[k]:
                    s[j] = gone if key=='F' else [k]
                    team[j],trace[j] = False,2
        else:
            both = False
            if key in 'CJ':
                ages,starts = [],[]
                for j in new:
                    k = d['hour_k'][:i,:,j].ravel()
                    zero = np.flatnonzero(~k)
                    if not k[-1] or not len(zero):
                        continue
                    starts.append(zero[-1]+1)
                    for t in range(i-2,-1,-1):
                        x = d['hh'][t].round(12)
                        valid = d['fresh'][t]&np.isfinite(x)&(x>0)
                        if not valid[j]:
                            break
                        if (valid&((x>x[j])|((x==x[j])&(np.arange(len(old))<j)))).sum()>=3:
                            ages.append(t+1)
                            break
                if len(ages)==2 and (key=='J' or starts[0]!=starts[1]):
                    both = all(min(ages)<=u//9<=max(ages) for u in starts)
            if not both:
                team[new[1]],trace[new[1]] = False,2
                if key!='D':
                    s[new[1]] = [shared]
        return team
    team = old.copy()
    for j,watch in list(s.items()):
        sold = np.argwhere(fills[-9:,watch]<0)
        for r,col in sold:
            if key in 'AG':
                t = len(fills)-9+r
                k = watch[col]
                a = np.flatnonzero(fills[:t,k]>0)[-1]
                price = d['hour_o'][:i,:,k].reshape(-1)
                if np.round(np.log(price[t]/price[a])-(.001 if key=='A' else 0),12)<=0:
                    trace[j] = 4
                    continue
            del s[j]
            team[j],trace[j] = True,3
            break
    if (team!=old).any():
        return team
