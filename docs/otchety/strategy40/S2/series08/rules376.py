"""A claim on one name can prevent continuation in a previously occupied sector."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .join import FILES,MATCH,VARIABLE,setup,trade,detail as summary,coverage

KEYS='ABCTUXRHIJ'
PAIRS=[(k,'T',0.) for k in 'ABC']
GROUPS=[(k,) for k in KEYS]
OTHER=dict(A='HXR',B='IXR',C='JXRU')


class Policy:
    @staticmethod
    def peers(j):
        return [NAMES.index(h) for sector in SECTORS if NAMES[j] in sector.split()
                for h in sector.split() if h!=NAMES[j]]

    @staticmethod
    def stream(p,k,x):
        return x|p.late[p.first:]

    @staticmethod
    def arrive(p,k,d,j,x,h):
        if k!='R' and x:
            return 1,h,-1,8 if k in 'ACU' and p.rights_d[d,j] else 4
        if k!='X' and p.late[p.first+d,j]:
            limit=8 if k in 'BCU' else 4
            if d+limit<len(p.days):
                return 2,51,-1,limit
        return None

    @staticmethod
    def short(origin):
        return 4

    @staticmethod
    def term(p,k,d,j,origin,maximum,peer):
        if maximum==4 or k=='C' and peer:
            return 4,-1
        for t in range(d,d+4):
            if origin==1 and p.n[p.first+t,j]:
                return 4,t
            if origin==2 and p.rights_m[t+1,j]:
                return 4,t+1
        return 8,-1


def rules(p):
    return setup(p,KEYS,Policy)


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg,PAIRS,OTHER)
    effects=np.zeros((2,2,2),np.int64)
    for a in b['C'][b['C']['q']>0]:
        d,j=int(a['day']),a['j']
        if p.calendars['C']['neighbors'][d,j]:
            origin=a['origin']
            h=8 if origin==2 or p.rights_d[d,j] else 4
            if Policy.term(p,'U',d,j,origin,h,False)[0]==8:
                effects[int(d>=p.split),origin-1]+=[1,a['net']]
    z['C']['removed']=effects/[1,100]
    return z


def checks(k,s):
    t=s['base']['extra'][k]
    v,w=[s['base']['arms'][h] for h in (k,'T')]
    return dict(relative=min(t['comparison'])>0,**{
        key:min(t[key]['money'])>0 and (key in 'XR' or min(t[key]['scaled'])>0)
        for key in OTHER[k]},risk=v['drawdown_pct']<w['drawdown_pct'],
        trading=v['annual_pct']>=w['annual_pct'],
        capacity=all(v[f]<=w[f] for f in ('over_buy','over_sell')))


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,KEYS) and min(t['paired'])>=20 and min(t['actions'].sum(1))>=10
            and (k!='C' or min(t['removed'][:,:,0].sum(1))>=10))
