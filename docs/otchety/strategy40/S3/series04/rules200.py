import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    start=s.setdefault('birth',np.full(len(old),len(held)-9))
    start[~p.prev]=9*i
    on=d['hour_k'][i-1,8]
    if p.meeting:
        s.clear()
        s.update(birth=start)
        return p.base
    if 'owner' not in s:
        for t,j in zip(*np.where((fills[-9:]<0)&~h&p.prev)):
            end=9*(i-1)+t
            begin=np.flatnonzero(fills[:end,j]==1)[-1]
            if begin<start[j]:
                continue
            s.update(owner=j,day=i,begin=begin,end=end)
            if key=='C':
                for u,m in zip(*np.where(p.denied[begin:end+1])):
                    if m!=j and on[m] and not (fills[begin+u:,m]>0).any():
                        s['extra']=m
                        break
            break
    if s.get('owner',-1)<0:
        return None
    j=s['owner']
    target=p.base.copy()
    target[j]=False
    trace[j]=1 if s['day']==i else 2
    if key=='E':
        return target if s['day']==i else None
    if key=='A':
        end=s['end']
        price=d['hour_c'][:i,:,j].ravel().round(12)
        high=np.nanmax(price[s['begin']:end])
        idx=max(end,len(held)-9)
        approved=(d['hour_k'][:i,:,j].ravel()[idx:]&(price[idx:]>=high)).any()
    elif key=='C' and 'extra' in s:
        m=s['extra']
        approved=not on[m] or (fills[9*(s['day']):,m]>0).any()
        if not approved:
            target[m]=True
            trace[m]=4
    else:
        approved=on[j]
    if approved:
        trace[j]=5
        s['owner']=-1
        return p.base
    if key in 'BF':
        if 'extra' in s and not on[s['extra']]:
            s['extra']=-1
        if 'extra' not in s:
            active=d['hour_k'][i-1]
            prior=np.vstack((d['hour_k'][i-2,8],active[:-1]))
            can=~p.base&on&p.passed&d['fresh'][i-1]
            ready=active&~prior&can
            for t,m in zip(*np.where(ready)):
                prev=d['hour_c'][i-2,:,m]
                if key=='F' or (np.isfinite(prev).all() and d['hour_c'][i-1,t,m]>prev.max()):
                    s['extra']=m
                    trace[m]=3
                    break
        if s.get('extra',-1)>=0:
            target[s['extra']]=True
    return target if (old!=target).any() else None
