import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    h = held[-1].astype(bool)
    if p.init or p.meeting:
        options=np.flatnonzero(p.base)
        s['order']=options[np.argsort(-p.x[options],kind='stable')]
    rank=s['order']
    active=h & old & p.base
    team=p.base.copy()
    if p.meeting or p.init:
        s.pop('line',None)
    sold=np.flatnonzero((fills[-9:]<0).any(0))
    free=rank[~h[rank]]
    if key!='D' and len(sold)>=2 and len(free)>=2:
        s['line']=(i,sold[:2],free.copy(),free[0])
    if 'line' in s:
        start,prior,waiting,j=s['line']
        issued=np.array([],int)
        if key=='E' or (key in 'BF' and start==i):
            issued=waiting[:1]
        if key=='A':
            v=d['hour_k'][:i].reshape(-1,len(old))
            on=(v[-9:]&~v[-10:-1]).any(0)&v[-1]
            issued=waiting[on[waiting]][:1]
        if key in 'BF' and start<i and h[j]:
            t=np.flatnonzero(fills[:,j]>0)[-1]
            assert t>=9*start
            count=2 if key=='B' else 1
            bought=d['hour_o'][t//9,t%9,j].round(12)
            if i-t//9>=count and d['fresh'][i-count:i,j].all() and (d['c'][i-count:i,j].round(12)>bought).all():
                issued=waiting
        if key=='C' and start<i and d['fresh'][i-2:i][:,prior].all():
            moves=np.diff(d['c'][i-2:i][:,prior].round(12),axis=0)
            if moves.prod()<0:
                issued=waiting
        trace[waiting]=1 if start==i else 2
        trace[issued]=3 if start==i else 4
        left=waiting[~np.isin(waiting,issued)]
        team[left]=False
        if len(left):
            s['line']=(start,prior,left,j)
        else:
            del s['line']
    if p.meeting or p.init or (team!=old).any():
        return team
