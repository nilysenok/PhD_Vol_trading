"""A four-day right only after an actual daytime liquidation caused by N."""
from . import priority
from .priority import FILES,VARIABLE,MATCH,make,trade,checks,coverage,later,loss

KEYS='ABCTX'
GROUPS=[(k,) for k in KEYS]
PAIRS=[(k,'T',0.) for k in 'ABC']


class Policy:
    @staticmethod
    def edge(k):
        return 4 if k=='X' else 8

    @staticmethod
    def choose(p,k,d,j,x,old):
        i=p.first+d
        parent=-1
        if (k in 'ABC' and old is not None and old['origin']==1 and old['nday']>=0
                and old['q'] and d<=int(old['day'])+8):
            parent=int(old['day'])
        if parent>=0 and k=='B' and p.morning[i,j] and d+4<len(p.days):
            return 3,6 if x else 0,parent
        if x and d+Policy.edge(k)<len(p.days):
            if k=='C' and parent>=0 and not p.close[i,j,p.clock[i,j]-1]<old['x']:
                return 0,7,-1
            return 1,1,parent if k=='C' else -1
        if k=='A' and parent>=0 and p.late[i,j] and d+4<len(p.days):
            return 2,2 if x else 0,parent
        return 0,2 if x else 0,-1

    @staticmethod
    def term(p,k,d,j,origin,paid):
        if k=='X' or origin!=1:
            return 224,d+4,-1
        if paid:
            t=later(p.n,p.first+d,j)
            if t>=0:
                return 224,d+4,t-p.first
        return 440,d+8,-1


def rules(p):
    return make(p,KEYS,Policy)


def detail(p,b,arr,cfg):
    z=priority.detail(p,b,arr,cfg,PAIRS)
    z['C']['prevented']=loss(p,p.calendars['C']['reason'],b['T'])
    return z


def power(k,s):
    t=s['extra'][k]
    actions=t['prevented'][:,7,0] if k=='C' else t['pieces'][:,1 if k=='A' else 2,0]
    return coverage(s,'TX') and min(t['paired'])>=20 and min(actions)>=10
