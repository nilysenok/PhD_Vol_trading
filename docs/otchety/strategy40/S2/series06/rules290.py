"""Regular exposure, upside pressure, and a synchronous sector alternative."""
import numpy as np
from k12dev import past
from series05.rules230 import strongest
from series04.rules180 import scale,normalized
from .rules267 import moves,history,detail as ordinary,checks as required,power as enough
from .rules268 import conditions,choose
from .rules276 import OTHERS,MATCH,VARIABLE,SLOTS,FILES as OLD
FILES=(*OLD,'rules276.py')
GROUPS=[tuple(pair) for pair in ('AD','BT','CU')]
PAIRS=[(k,d,0.) for k,d in GROUPS]


def pair(p,z,s,u):
    left,right=np.zeros_like(u),np.zeros_like(u)
    busy=np.full(z.shape[1],-1)
    for i in range(p.first,len(z)-4):
        for h in range(12):
            names=[j for j in OTHERS if u[i,j,h]]
            if not names:
                continue
            j=min(names,key=lambda j:(z[i,j,h]/s[i,j,h],j))
            peers=[v for v in OTHERS[j] if z[i,v,h]>=0]
            if peers:
                v=min(peers,key=lambda v:(z[i,v,h],v))
                if max(busy[v],busy[j])<i:
                    busy[v]=busy[j]=i+4
                    left[i,j,h]=right[i,v,h]=True
                    p.peer['C',i,j]=v
                    p.peer['U',i,v]=j
            break
    return left,right


def tag(p,key,row,cfg,earlier):
    d,j=int(row['day']),int(row['j'])
    row['pair_id']=d+1 if key in 'CU' else 0
    row['mate']=p.peer[key,d+p.first,j] if key in 'CU' else -1


def rules(p):
    z,s,u,cases=conditions(p)
    m,_=history(z)
    y=sum(p.low[:,:,SLOTS+k]*p.volume[:,:,SLOTS+k] for k in range(3))
    hot=y>2*past(y.reshape(len(y),-1),60,120).reshape(y.shape)
    up=strongest(p.close[:,:,45])[:,:,None]&(s>0)&(u>0)&(z>0)&(z>m+3*s)
    up&=np.isfinite(moves(p,SLOTS-3)+moves(p,SLOTS-6))
    i,j,h=np.indices(z.shape)
    n=i-p.first+3*j
    regular=(n%26==0)&(h==n//26%12)
    p.entries,p.peer={},{}
    c,w=pair(p,z,s,cases[0])
    out={}
    for k,b in zip('ABCDTU',[cases[0],cases[0]&hot,c,regular,up&hot,w]):
        rule=out[k]=choose(p,k,z,s,b)
        if k not in 'CU':
            for i,j in zip(*np.where(rule.signal)):
                p.peer[k,i,j]=j
    p.extra_fields=[('pair_id','i4'),('mate','i2')]
    p.prepare=tag
    return out


def detail(p,b,arr,cfg):
    extra={}
    for k,d in GROUPS:
        left,right=b[k],b[d]
        proxy={k:left,'D':right}
        m={k:arr[k],'D':arr[d]}
        pair_info=ordinary(p,proxy,m,cfg)
        extra[k]=pair_info[k]
        extra[d]=pair_info['D']
    def clock(k):
        x=b[k]
        return [scale(p,x[x['buy']==t+3+cfg.delay]) for t in SLOTS]
    extra['A']['balanced']=sum(normalized(a,d) for a,d in zip(clock('A'),clock('D')))
    x,y=b['C'],b['U']
    for label in ('day','pair_id','limit','buy'):
        assert np.array_equal(x[label],y[label])
    assert np.array_equal(x['j'],y['mate']) and np.array_equal(y['j'],x['mate'])
    both=(x['q']>0)&(y['q']>0)
    def residual(v):
        i=v['day']+p.first
        move=p.market[i+4,v['sell']%54,0]/p.market[i,v['buy'],0]-1
        return v['net']/v['debit'].clip(min=1)-move
    inc=(residual(x)-residual(y))*np.minimum(x['debit'],y['debit'])
    masks=[both&np.isfinite(inc)&a for a in (x['day']<p.split,x['day']>=p.split)]
    extra['C'].update(matches=[a.sum() for a in masks],matched=[inc[a].sum()/100 for a in masks],
                      only_left=((x['q']>0)&~both).sum(),only_right=((y['q']>0)&~both).sum())
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**required(k,s),clock=k!='A' or min(t['balanced'])>0,
                peer=k!='C' or min(t['matched'])>0)


def power(k,s):
    d=s['extra'][dict(GROUPS)[k]]
    return (enough(k,s) and min(d['indices'])>=20 and d['missing']<=.05*d['count']
            and (k!='C' or min(s['extra'][k]['matches'])>=20))
