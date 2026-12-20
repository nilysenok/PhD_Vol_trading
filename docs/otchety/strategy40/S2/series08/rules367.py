"""One continuing position. A later signal cannot spend the reserved proceeds."""
import numpy as np
from .combined import (FILES,VARIABLE,MATCH,trade,checks,changes,coverage,make,extra,overlap)

KEYS='ABCTUXR'
GROUPS=[(k,) for k in KEYS]
PAIRS=[(k,'T',0.) for k in 'ABC']


class Policy:
    @staticmethod
    def edge(k):
        return 4 if k in 'TX' else 8

    @staticmethod
    def choose(p,k,d,j,x,old):
        z=0
        if x:
            if k!='R' and d+Policy.edge(k)<len(p.days):
                return 1,1,-1
            z=2 if d+Policy.edge(k)>=len(p.days) else 6
        span=8 if k in 'CR' else 4
        if k not in 'XU' and d+span<len(p.days) and p.late[p.first+d,j]:
            return 2,z,-1
        return 0,z,-1

    @staticmethod
    def term(p,k,d,j,origin,paid):
        i=p.first+d
        h=4
        mark=-1
        if origin==1 and k not in 'XT':
            h=8
            if paid:
                n=8 if k=='B' else 4
                for l in range(n):
                    if p.n[i+l,j]:
                        mark=d+l
                        h=l+1 if k=='B' else 4
                        break
        if origin==2 and k in 'RC':
            h=8
            if k=='C' and paid:
                for l in range(1,4):
                    if p.daytime[i+l,j]:
                        h,mark=l+4,d+l
                        break
        return h*54+8,d+h,mark


def rules(p):
    r=make(p,KEYS,Policy)
    p.daytime=r['X'].signal
    return r


def detail(p,b,arr,cfg):
    z=extra(p,b,arr,cfg,PAIRS,'U')
    z['R']['joint_hours']=overlap(p,b['R'],b['U'])
    ref={(a['day'],a['j'],a['buy']):a['sell'] for a in b['T'] if a['q']}
    for k in 'ABC':
        x=b[k]
        totals=np.zeros((2,2),np.int64)
        for a in x[x['q']>0]:
            key=(a['day'],a['j'],a['buy'])
            part=int(a['day']>=p.split)
            totals[part,0]+=key in ref and ref[key]!=a['sell']
            totals[part,1]+=a['origin']==2 and a['nday']>=0
        z[k].update(altered=totals,late=changes(p,x[x['origin']==2],b['R'],cfg),
                    day=changes(p,x[x['origin']==1],b['U'],cfg))
    return z


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,'TURX') and min(t['paired'])>=20 and min(t['altered'][:,0])>=10
            and (k!='C' or min(t['altered'][:,1])>=10))
