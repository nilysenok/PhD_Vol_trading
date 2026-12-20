"""Only information through the original selloff can determine the trading hour."""
from decimal import Decimal
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from series06.rules267 import shocks
from .orders import source,install,parts,compare,coverage,PAIRS,VARIABLE,FILES as OLD

FILES=(*OLD,'../rules81.py','../series04/verify_path.py','../series06/verify_later.py')
GROUPS=[tuple('ABCDTU')]
OTHERS={NAMES.index(n):[NAMES.index(x) for x in g.split() if x!=n]
        for g in SECTORS for n in g.split()}


def wait(p,i,j,h,z):
    a=h-3
    x,y=p.market[i,a,0],p.market[i,h-1,3]
    flag=np.isfinite(x+y)
    delay=flag and y>=x
    weak=False
    if flag and j in OTHERS and p.present[i,OTHERS[j],a:h].all():
        old=np.prod([Decimal(str(v)) for v in p.open[i,OTHERS[j],a]])
        last=np.prod([Decimal(str(v)) for v in p.close[i,OTHERS[j],h-1]])
        d=lambda v:Decimal(str(v))
        weak=last>=old and d(p.close[i,j,h-1])*d(x)<d(p.open[i,j,a])*d(y)
    names=z[i,:,(a-7)//3]
    return delay,weak,names.sum()>int(names[j])


def rules(p):
    src,h=source(p)
    z=shocks(p)[2]
    choices={k:h.copy() for k in 'ABC'}
    for i,j in zip(*np.where(src.signal)):
        for k,r in zip('ABC',wait(p,i,j,h[i,j],z)):
            if r:
                choices[k][i,j]=46
    return install(p,src,dict(**choices,D=h,T=h,U=46))


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg)
    for k in 'ABC':
        extra[k].update(evening=compare(p,b[k],b['U'],cfg))
    x=b['B']
    x=x[(x['q']>0)&(x['buy']==46+cfg.delay)]
    count=np.zeros(2,int)
    value=np.zeros(2)
    for r in x:
        i,j=r['day']+p.first,r['j']
        d,t=divmod(r['sell'],54)
        ratio=p.open[i+d,OTHERS[j],t]/p.open[i,OTHERS[j],r['buy']]
        if np.isfinite(ratio).all():
            part=int(r['day']>=p.split)
            count[part]+=1
            value[part]+=(r['net']-r['debit']*(ratio.mean()-1))/100
    extra['B'].update(delayed=len(x),tracked=count,sector=value)
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(other=min(z['evening']['scaled'])>0,sector=k!='B' or min(z['sector'])>0,
                net=min(np.subtract(t['arms'][k]['halves'],t['arms']['U']['halves']))>0)


def power(k,s):
    z=s['extra'][k]
    enough=k!='B' or (min(z['tracked'])>=20 and sum(z['tracked'])>=.95*z['delayed'])
    return coverage(s,'DTU') and min(z['shifted']+z['evening']['shifted'])>=10 and enough
