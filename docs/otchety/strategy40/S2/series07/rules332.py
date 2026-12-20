"""Only after a daytime purchase, detect the first separate evening correction."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from book import price,cents,charge
from series03.rules159 import signal as evening
from series04.longbook import block
from .orders import source,install,coverage,VARIABLE,FILES as OLD
from .rules311 import pairs
from .at_open import mixed

FILES=(*OLD,'rules311.py','../series03/rules159.py','../series03/rules152.py','../series03/rules139.py')
PAIRS=[(k,'T',0.) for k in 'ABC']
GROUPS=[tuple('ABCTU'),('X',)]


def later(n,i,j):
    return next((t for t in range(i,i+4) if n[t,j]),-1)


def execute(p,key,i,j,o,q,cost,cfg,limit):
    assert int(p.entries[key][i,j])+cfg.delay<=44
    if key=='U':
        return limit
    if key in 'XT':
        return 224
    t=later(p.n,i,j)
    if t<0:
        return 224
    f=p.close[t+1,j,1]
    if key=='A':
        return (t-i+5)*54+8 if f<p.close[t+1,j,0] else 224
    if key=='C' and f>=p.close[t,j,45]:
        return 224
    return (t-i+1)*54+8


def setup(p,src,h,n):
    active=block(p,src.signal,8)
    def mask(value):
        return np.where(active,value,np.nan)
    r=replace(src,signal=active,accept=active,anchor=np.full_like(src.anchor,440),
              shock=mask(src.shock),reference=mask(src.reference),scale=mask(src.scale))
    rules=install(p,r,dict.fromkeys('ABCTU',h))
    entries=p.entries
    rules.update(install(p,src,dict(X=h)))
    entries.update(p.entries)
    p.entries=entries
    p.extra_fields.extend([('release','i4'),('nday','i4')])
    p.execute,p.n=execute,n
    return rules


def rules(p):
    src,h=source(p)
    return setup(p,src,h,block(p,evening(p)[2],5))


def trade(p,rules,cfg,groups):
    b=mixed(p,rules,cfg,groups)
    for k,x in b.items():
        x['release']=x['day']+(4 if k=='X' else 8)
        x['nday']=-1
        if k!='X':
            for r in x:
                if r['q']:
                    t=later(p.n,p.first+r['day'],r['j'])
                    if t>=0:
                        r['nday']=t-p.first
    return b


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        cash=np.zeros(2)
        pieces=np.zeros((4,3),np.int64)
        for r in x[x['q']>0]:
            d,t,j=int(r['day']),int(r['nday']),r['j']
            cash[int(d>=p.split)]+=r['net']/100-r['debit']*p.rf[d+1:d+1+int(r['sell'])//54].sum()/100
            if t>=0:
                q=int(r['q'])
                mark=cents(Decimal(str(p.close[p.first+t,j,45]))*q)
                first=mark-sum(charge(q,price(r['o'],cfg.bp)))
                pieces[t-d]+=[1,first,int(r['net'])-first]
        z=extra[k]=dict(adjusted=cash,by_lag=pieces[:,0],early=pieces[:,1]/100,late=pieces[:,2]/100)
        if k in 'ABC':
            z.update(pairs(p,x,b['T']),long=pairs(p,x,b['U']))
    own={(r['day'],r['j']):r for r in b['T']}
    only=[r for r in b['X'] if (r['day'],r['j']) not in own]
    excluded=[r for r in only if r['q']]
    difference=[int(own[r['day'],r['j']]['net'])-int(r['net']) for r in b['X'] if (r['day'],r['j']) in own]
    extra['T'].update(omitted=sum(int(r['net']) for r in excluded)/100,count_omitted=len(excluded),
                      only=len(only),edge=sum(r['day']+8>=len(p.days) for r in only),
                      retained_delta=sum(difference)/100)
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra']
    return dict(cash=all(min(np.subtract(z[k]['adjusted'],z[r]['adjusted']))>0 for r in 'TU'),
                reserve=t['arms'][k]['net']>t['arms']['X']['net'])


def power(k,s):
    return coverage(s,'TUX') and min(s['extra'][k]['changes'])>=10
