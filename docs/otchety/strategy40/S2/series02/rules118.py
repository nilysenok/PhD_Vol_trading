"""Fixed opening benchmark versus a delayed sale in a daily drawdown."""
from dataclasses import replace
import numpy as np
from performance import contrast
from .rules115 import rules as prior
from .auction import PAIRS
from .rules113 import peers
from .daily import sources
FILES=('auction.py','rules115.py','rules113.py','../rules81.py')
GROUPS=[tuple('ABCDT')]


def rules(p):
    z=sources(p)
    u=prior(p)['C']
    m=peers(u.shock)[0]
    e=u.accept&z['base']&np.isfinite(m)
    d=replace(u,signal=e,accept=e,end=25)
    q=np.sqrt(d.reference*d.anchor)
    return dict(A=replace(d,target=d.reference),B=replace(d,target=d.reference*np.exp(m)),
                C=replace(d,target=np.where(z['level']<=-z['sd'],np.inf,q)),
                D=d,T=replace(d,target=q))


def detail2(p,b,arr,cfg):
    t=contrast(p,arr['C'],arr['T'],cfg,0,False)
    t['added']=(b['C']['net'].sum()-b['T']['net'].sum())/100
    a=b['B'][b['B']['q']>0]
    i,j=a['day']+p.first,a['j']
    ref=p.close[i-1,j,51]
    m=peers(np.log(p.close[:,:,0]/np.roll(p.close[:,:,51],1,axis=0)))[0]
    t['over']=(a['o']>=ref*np.exp(m[i,j])).sum()
    return t
