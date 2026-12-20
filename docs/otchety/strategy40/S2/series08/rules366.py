"""Earlier evening versus a future daytime appointment."""
from .combined import (FILES,VARIABLE,MATCH,trade,checks,changes,coverage,make,extra)

KEYS='ABCTXR'
GROUPS=[(k,) for k in KEYS]
PAIRS=[(k,'X',0.) for k in 'ABC']


class Policy:
    @staticmethod
    def edge(k):
        return 8 if k=='T' else 4

    @staticmethod
    def choose(p,k,d,j,x,old):
        if d+Policy.edge(k)>=len(p.days):
            return 0,2 if x else 0,-1
        if x and k!='R':
            return 1,1,-1
        src=-1
        if k=='X' or not p.late[p.first+d,j]:
            return 0,6 if x else 0,-1
        if k=='B':
            if old is None or old['origin']!=1 or not old['q']:
                return 0,0,-1
            src=int(old['day'])
        return 2,6 if x else 0,src

    @staticmethod
    def term(p,k,d,j,origin,paid):
        h=1 if k=='C' and origin==2 else 4
        return 54*h+8,d+(8 if k=='T' else h),-1


def rules(p):
    return make(p,KEYS,Policy)


def detail(p,b,arr,cfg):
    z=extra(p,b,arr,cfg,PAIRS,'T')
    z['C']['evening']=changes(p,*(b[k][b[k]['origin']==2] for k in 'CA'),cfg)
    return z


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TRX') and min(t['paired'])>=20 and min(t['pieces'][:,1,0])>=10
