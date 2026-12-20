"""A single admissible order selected from the clocks known at its own decision."""
import numpy as np
from series06.rules260 import broad,high
from .join import FILES as OLD,MATCH,VARIABLE,setup,trade,detail as summary,coverage
from .rules376 import Policy as Previous

FILES=(*OLD,'rules376.py','rules375.py')
KEYS='ABCXUWHIJ'
PAIRS=list(zip('ABC','HIJ',[0.]*3))
GROUPS=[(k,) for k in KEYS]
OTHER=dict(A='XUW',B='XUW',C='XUWA')


class Policy:
    peers=staticmethod(Previous.peers)

    @staticmethod
    def stream(p,k,x):
        if k=='W':
            d,j=np.indices(x.shape)
            return ((d+7*j)%24==0)&(d+8<len(x))
        if k=='X':
            return x
        if k=='U':
            return p.rights_m
        first=p.rights_l if k=='B' else x
        return p.rights_m|first|p.late[p.first:]

    @staticmethod
    def arrive(p,k,d,j,x,h):
        if k=='W':
            q=((d+7*j)//24)%4
            return (3,4,1,2)[q],(2,8,25,51)[q],-1,(1,4,8,4)[q]
        if k!='X' and p.rights_m[d,j]:
            return 3,2,d-1,4
        if k=='B' and p.rights_l[d,j]:
            return 4,8,d-4,4
        if k in 'ACX' and x:
            return 1,h,-1,8 if k!='X' and d+8<len(p.days) else 4
        assert p.late[p.first+d,j]
        return 2,51,-1,4

    @staticmethod
    def short(origin):
        return 1 if origin==3 else 4

    @staticmethod
    def term(p,k,d,j,origin,maximum,peer):
        if k=='W':
            return maximum,-1
        if origin==3:
            return 4 if p.strong[d,j] else 1,-1
        if maximum==4:
            return 4,-1
        assert origin==1 and k in 'AC'
        for t in range(d,d+4):
            if p.n[p.first+t,j]:
                return 4,t
        if k=='C':
            for t in range(d,d+5):
                if t>d and (p.rights_m[t,j] or p.rights_l[t,j]):
                    return 4,t
                if t<d+4 and p.late[p.first+t,j]:
                    return 4,t
        return 8,-1


def rules(p):
    r=setup(p,KEYS,Policy)
    p.strong=(broad(p)['A'].accept|high(p)['B'].accept)[p.first:]
    assert not (p.strong&~p.rights_m).any()
    return r


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg,PAIRS,OTHER)
    c=np.zeros((2,2,2),np.int64)
    for a in b['C'][b['C']['q']>0]:
        d,j,t=int(a['day']),a['j'],int(a['nday'])
        if t>=0 and not p.n[p.first+d:p.first+d+4,j].any():
            assert a['origin']==1 and a['due']==224
            stamp=int(t>d and (p.rights_l[t,j] or p.rights_m[t,j]))
            c[int(d>=p.split),stamp]+=[1,a['net']]
    z['C']['competition']=c/[1,100]
    return z


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['comparison'])>0,**{
        key:min(t[key]['money'])>0 and (key in 'XU' or min(t[key]['scaled'])>0)
        for key in OTHER[k]},goals=all(s['base']['tests'][k]['goals']),
        removals=all(min(s[sc]['extra'][k][col])>0 for sc in ('base','b7','late','joint','b12')
                     for col in ('cut','delta_cut')))


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,KEYS) and min(t['paired'])>=20 and min(t['actions'].sum(1))>=10
            and (k!='B' or min(t['pieces'][:,3,0])>=10)
            and (k!='C' or min(t['competition'][:,:,0].sum(1))>=10))
