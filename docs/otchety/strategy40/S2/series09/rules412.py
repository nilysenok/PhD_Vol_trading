"""X is an independent shadow account, observed at the decision boundary only."""
import numpy as np
from series06.rules268 import conditions
from series07.orders import source
from series07.at_open import mixed
from .rules401 import FILES as BASE,attach,overlap,GROUPS,PAIRS,VARIABLE,MATCH,coverage,enough
from .select import detail as describe,checks as required
from .rules398 import orders
from .corridor import choose,departure

FILES=(*BASE,'rules401.py','verify_free.py','test_free.py')


def state(x,d,j,t,f):
    today=54*d
    now=today+t
    if f>t:
        f=0
    reserve=occupied=False
    last=-1
    for a in x:
        start=int(a['day'])*54
        if start>today:
            break
        if start<today and a['release']>=d:
            reserve=True
        if start+int(a['buy'])>=now or not a['q']:
            continue
        occupied=start+int(a['sell'])>=now
        last=-1 if occupied else start+int(a['sell'])
    return occupied,last,reserve,f


def rules(p):
    src,h=source(p)
    raw=conditions(p)[3][0]
    p.raw=np.where(raw.any(2),10+3*raw.argmax(2),0)
    t=choose(p,dict(T=departure))['T']
    out=attach(p,orders(p,dict.fromkeys('ABCT',t)),'X',src,h,4)
    p.extra_fields.extend([('effective','i1'),('occupied','?'),('last_sale','i4'),('frozen','?'),('first_x','i2')])
    original=p.prepare
    def before(p,k,a,cfg,earlier):
        original(p,k,a,cfg,earlier)
        a['effective'],a['last_sale']=1,-1
        if k not in 'ABCT':
            return
        d,j=int(a['day']),a['j']
        t=a['known_at']-d*54
        live,end,locked,f=state(p.old_x[j],d,j,t,p.raw[p.first+d,j])
        a['occupied'],a['last_sale'],a['frozen'],a['first_x']=live,end,locked,f
        a['effective']=dict(A=not live,B=0<=end<d*54,C=not locked and not f,T=True)[k]
    p.prepare,p.adjust=before,True
    return out


def trade(p,rules,cfg,groups):
    b=mixed(p,dict(X=rules['X']),cfg,[('X',)])
    p.old_x={j:b['X'][b['X']['j']==j] for j in range(17)}
    b.update(mixed(p,{k:r for k,r in rules.items() if k!='X'},cfg,groups[:-1]))
    return b


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABCT':
        x,y=b[k],b['X']
        a=extra[k]
        a['overlap']=overlap(p,x,y)
        a['before']=overlap(p,x[x['occupied']],y)
        a['later']=overlap(p,x[~x['occupied']],y)
        a['held']=x['occupied'].sum()
        a['orders']=(x['effective']==0).sum()
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(required(k,s),apart=min(t['overlap'][:,4])>0)


def power(k,s):
    return enough(k,s) and coverage(s,'X')
