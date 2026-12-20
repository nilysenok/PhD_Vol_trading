"""Only observable same-morning declines can enter the three primary calendars."""
import numpy as np
from dataclasses import replace
from .rules236 import rules as broad,FILES as P
from .rules238 import rules as volume,FILES as Q
from .rules235 import rules as regained,FILES as R
from .rules224 import block,scale,normalized,morning,lag
from series04.rules178 import recovery,FILES as H

FILES=(*P,*Q,*R,*H,'rules236.py','rules238.py','rules235.py','../series04/rules178.py')
MATCH=False
GROUPS=[tuple('ABCDUV'),('T',)]
PAIRS=[('A','D',0.),('B','A',0.),('C','B',0.)]


def calendars(p,first,second,third):
    source=np.select([first,second,third],[1,2,3],0)
    return source,[block(p,(source>0)&(source<=i),4) for i in (1,2,3)]


def rules(p):
    n=morning(p)
    a=broad(p)['A'].accept|volume(p)['B'].accept
    b=regained(p)['A'].accept
    c=(lag(block(p,recovery(p).signal,5))==1)&(p.close[:,:,1]<p.close[:,:,0])
    p.origin,all_days=calendars(p,a,b,c)
    stock={}
    for k,h,e in zip('ABC','DUV',all_days):
        stock[k]=replace(n,signal=e,accept=e)
        stock[h]=replace(stock[k],anchor=np.full_like(n.anchor,62))
    t,j=np.indices(a.shape)
    ordinary=((t-p.first+7*j)%126==0)&(t>=p.first)&(t+4<len(t))
    stock['T']=replace(n,signal=ordinary,accept=ordinary)
    return stock


def detail(p,b,arr,cfg):
    extra={}
    for (k,h,_),t in zip(PAIRS,'DUV'):
        x,y=b[k],b[t]
        for field in ('day','j','buy','q','debit','o'):
            assert np.array_equal(x[field],y[field])
        src=p.origin[x['day']+p.first,x['j']]
        assert (src>0).all()
        filled=x['q']>0
        here={(r['day'],r['j']):r for r in x[filled]}
        other=b[h]
        previous={(r['day'],r['j']):r for r in other[other['q']>0]}
        for key in set(here)&set(previous):
            if k!='A':
                assert np.array_equal(here[key],previous[key])
        missed=[previous[z]['net'] for z in set(previous)-set(here)]
        added=[here[z]['net'] for z in set(here)-set(previous)]
        if k!='A':
            assert sum(added)-sum(missed)==x['net'].sum()-other['net'].sum()
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,b[h])),
                 short=normalized(scale(p,x),scale(p,b[t])),
                 ordinary=normalized(scale(p,x),scale(p,b['T'])),
                 counts=[(filled&(src==i)).sum() for i in (1,2,3)],
                 contributions=[x['net'][src==i].sum()/100 for i in (1,2,3)],
                 skipped=[len(missed),sum(missed)/100],new=[len(added),sum(added)/100])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,short=min(t['short'])>0,ordinary=min(t['ordinary'])>0,
                goals=all(s['base']['tests'][k]['goals']),
                robust=all(min(s[sc]['extra'][k][label])>0 for label in ('cut','delta_cut')
                           for sc in ('base','b7','late','joint','b12')))


def power(k,s):
    for h in ('T',dict(A='D',B='U',C='V')[k]):
        t=s['extra'][h]
        if min(t['indices'])<20 or t['missing']>.05*t['count']:
            return False
    return True
