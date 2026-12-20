"""Compare notional returns within predeclared ranges of the late drop."""
import numpy as np
from k12dev import past
from series04.rules180 import scale,normalized
from .filters import (filter_orders,detail as ordinary,fall,PAIRS,GROUPS,VARIABLE,MATCH,
                      common_checks,power as ready,FILES as OLD)
FILES=(*OLD,'filters.py')


def filters(p):
    def flow(a,b):
        x=(p.low[:,:,a:b]*p.volume[:,:,a:b]).sum(2)
        x[~p.present[:,:,a:b].all(2)]=np.nan
        return x
    t=flow(49,51)
    w=flow(47,49)
    day=flow(1,49)
    tail=flow(50,51)
    m=past(t,20,40)
    v=past(t,5,10)
    r=np.log(p.close[:,:,48]/p.open[:,:,47])
    z=np.log(p.close[:,:,50]/p.open[:,:,49])
    raw=fall(p,49,51)&(m>0)&(t>0)
    a=(t<m)&(day>=past(day,20,40))
    b=(t<m)&(w>0)&(r<0)&(-z*w>-r*t)
    c=(v<m)&(tail>past(tail,20,40))&(tail>flow(49,50))
    p.control=raw&(t>=m)&~c
    p.level=np.searchsorted([25,50],-z*10000,side='right')
    return raw,dict(A=a,B=b,C=c)


def rules(p):
    return filter_orders(p,*filters(p))


def subtotal(p,rows):
    x=rows[rows['q']>0]
    i=x['day']+p.first
    level=p.level[i,x['j']]
    idx=p.market[i,x['buy'],0]+p.market[i+4,x['sell']%54,0]
    for g in range(3):
        q=x[(level==g)&np.isfinite(idx)]
        yield scale(p,q),np.array([(q['day']<p.split).sum(),(q['day']>=p.split).sum()])


def detail(p,b,arr,cfg):
    extra=ordinary(p,b,arr,cfg)
    y=b['U']
    high=y[p.control[y['day']+p.first,y['j']]]
    extra['U'].update(high=(high['q']>0).sum(),high_net=high['net'].sum()/100)
    for k in 'ABC':
        z=np.zeros((2,2),int)
        parts=[]
        for (x,n),(v,m) in zip(subtotal(p,b[k]),subtotal(p,high)):
            yes=(n>0)&(m>0)
            z+=np.stack([n*yes,m*yes])
            parts.append(normalized(x,v))
        extra[k].update(bands=parts,in_both=z,against=np.sum(parts,0))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    result=dict(**common_checks(k,s),pressure=min(t['against'])>0)
    for name in ('base','m50','m100'):
        x=s[name]
        a,u=[x['arms'][r]['net'] for r in (k,'U')]
        paid,ref=[x['extra'][r]['debit'] for r in (k,'U')]
        result[name+'_cash']=a>u
        result[name+'_rate']=a*ref>u*paid and min(ref,paid)>0
    return result


def power(k,s):
    return ready(k,s) and np.min(s['extra'][k]['in_both'])>=20
