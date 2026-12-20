"""One episode and two intraday stopping times with a fallback next-day sale."""
from dataclasses import replace
import numpy as np
from book import Rule
from .daily import sources,lag
from rules76 import detail
FILES=('../rules76.py','../rules65.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def hit(c,limit):
    found=c[:,:,3:42]>=limit[:,:,None]
    return np.where(found.any(2),found.argmax(2)+4,0)


def rules(p):
    z=sources(p)
    low=z['base']&z['low']
    e=low&(lag(z['base']&~low)==1)
    e[-1]=False
    cutoff=np.log(z['ref']/lag(p.market[:,51,3,None]))-z['level']-2.5*z['sd']
    p.hold=e
    p.atband=hit(np.log(p.close/p.market[:,None,:,3]),cutoff)
    p.atstock=hit(p.close,lag(z['ref']))
    d=Rule(z['ref'],z['level'],z['sd'],e,e,np.full_like(cutoff,np.inf),e.astype(float),1,43,'hold')
    more=e|(lag(e)==1)
    return dict(A=replace(d,exit='atband'),B=replace(d,exit='atstock'),
                C=replace(d,signal=more,accept=more&low,exit='reopen'),D=d)


def detail2(p,b,arr,cfg):
    info=detail(p,b)
    info['D']=detail(p,dict(A=b['D'],B=b['D']))['A']
    for k in 'ABC':
        rows=b[k]
        yes=rows['q']>0
        yes&=rows['sell']<54 if k!='C' else ~p.hold[rows['day']+p.first,rows['j']]
        dates=np.unique(rows['day'][yes])
        info.setdefault(k,{})['actions']=[(dates<p.split).sum(),(dates>=p.split).sum()]
    return info
