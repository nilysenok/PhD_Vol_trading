"""One opportunity at 46 in a separate account. Availability precedes execution."""
import numpy as np
from series04.longbook import order,block
from series04.rules179 import signal,FILES as PRIOR
from series07.late import fall,strongest
from .corridor import coverage,scale,normalized
from .milestone import VARIABLE,PAIRS,setup,checks as required,power as enough
from .rules392 import FILES as COMMON,detail as summary

GROUPS=[tuple('ABCTF'),('N',)]
FILES=(*COMMON,*PRIOR,'verify_impulse.py','test_impulse.py','../series03/rules152.py','../series03/rules139.py',
       '../series05/rules230.py','../series05/rules224.py','../series07/late.py','../series07/verify_late.py')


def event(p,k,i,j,b,o,q,cfg,r):
    if k=='A' and p.n[i,j]:
        return 45
    if k=='B' and p.r[i,j] and not (p.close[i,j,b:51]>=r['center']).any():
        return 50
    return -1


def deadline(p,k,i,j,b,t,cfg):
    return 51 if k=='F' else t+1


def execute(p,k,i,j,o,q,cost,cfg,limit):
    if k=='N' or k=='C' and p.n[i,j]:
        g,y=p.close[i+1,j,:2]
        state=int(y<g) if np.isfinite(y+g) else -1
        p.current['morning']=state
        if k=='N':
            return 278 if state==1 else 56
        if state==0:
            return 100
    return 62


def construct(p,z,s,n,late):
    p.n,p.r=n,late
    r=setup(p,event,fallback=deadline)
    r['C'].anchor=np.full_like(z,100)
    r['N']=order(p,z,s,n,278)
    p.entries['N']=np.where(n,46,2)
    p.extra_fields.append(('morning','i2'))
    init,day=p.prepare,p.early
    def prepare(p,k,a,cfg,prior):
        a['morning']=-1
        if k!='N':
            init(p,k,a,cfg,prior)
            return
        a['known_at']=54*int(a['day'])+46
        a['release']=int(a['day'])+5
        a['trigger']=a['hit']=-1
        a['floor']=a['roof']=a['center']=np.nan
        p.current=a
    p.prepare,p.execute=prepare,execute
    p.early=lambda p,k,*args:k!='N' and day(p,k,*args)
    return r


def rules(p):
    z,s,u=signal(p)
    raw=strongest(p.close[:,:,45])&fall(p,49,51)
    return construct(p,z,s,block(p,u,5),block(p,raw,4))


def overlap(p,x,n):
    orders={(int(a['day']),int(a['j'])):a for a in n}
    sums=np.zeros((2,6,2),np.int64)
    for r in x[x['q']>0]:
        d,j=int(r['day']),r['j']
        a=sums[int(d>=p.split)]
        pos=[1,r['net']]
        begin,end=int(r['buy']),int(r['sell'])
        if (d,j) in orders:
            a[0]+=pos
            if orders[d,j]['q']:
                a[1]+=pos
        for t in range(d-5,d+2):
            s=orders.get((t,j))
            if s is None or not s['q']:
                continue
            left=(t-d)*54+int(s['buy'])
            right=(t-d)*54+int(s['sell'])
            if end==left:
                a[2]+=pos
            if max(begin,left)<min(end,right):
                a[5 if t>d else 4 if t<d else 3]+=pos
    return sums/[1,100]


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    for k in 'ABCTF':
        t=z[k]
        t['overlap']=overlap(p,b[k],b['N'])
        t['n_market']=normalized(scale(p,b[k]),scale(p,b['N']))
        t['n_cash']=[a.sum()/100 for a in np.split(arr[k]['net']-arr['N']['net'],[p.split])]
    return z


def power(k,s):
    return enough(k,s) and coverage(s,'N')


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(required(k,s),other=min(*t['n_cash'],*t['n_market'])>0)
