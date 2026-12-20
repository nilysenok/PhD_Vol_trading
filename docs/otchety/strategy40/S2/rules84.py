"""Breadth and turnover with explicit amplitude overlap."""
import numpy as np
from k12dev import past
from book import Rule,shock
GROUPS=[tuple('ABCDN')]
PAIRS=[(k,'N',0.) for k in 'ABC']


def filters(b,u,v):
    return dict(A=(b>=2/3)&(u+v<2),B=(b<=1/3)&(v<1),C=(u<1)&(v>=1),
                D=np.ones_like(u,bool),N=(u>=1)&(v>=1))


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    count=np.isfinite(x).sum(1,keepdims=True)
    b=((x<0).sum(1,keepdims=True)-(x<0).astype(int))/(count-1).clip(min=1)
    q=p.volume[:,:,1:3]*p.low[:,:,1:3]
    u,v=[a/past(a,20,40) for a in q.transpose(2,0,1)]
    e &= (count>=13)&np.isfinite(u+v)
    return {k:Rule(ref,x,s,e,e&mask,np.full_like(x,np.inf),c,3,9)
            for k,mask in filters(b,u,v).items()}


def matched(p,r,books):
    info={}
    for k in 'ABC':
        result=[]
        for first in (True,False):
            a=np.zeros((2,4,4))
            for ix,name in enumerate((k,'N')):
                b=books[name]
                f=b[(b['q']>0)&((b['day']<p.split)==first)]
                d,j=f['day']+p.first,f['j']
                g=np.floor(-r.shock[d,j]/r.scale[d,j]).astype(int).clip(2,5)-2
                np.add.at(a[ix],g,np.stack([np.ones(len(g)),f['debit'],f['gross'],f['net']],axis=1))
            amount=a[:,:,1].min(0)
            n=a[:,amount>0,0].sum(1)
            rate=a[:,:,2:]/a[:,:,1:2].clip(min=1)
            gap=amount@(rate[0]-rate[1])/max(1,amount.sum())*10000
            result.append(dict(count=n,turn=amount.sum()/100,gross=gap[0],net=gap[1]))
        info[k]=result
    return info
