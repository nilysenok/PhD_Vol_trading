"""Yesterday's evening signal and the current relative hour."""
import numpy as np
from series02.daily import lag
from series04.longbook import order
from series03.rules161 import recovery
from .corridor import departure,choose,coverage
from .select import GROUPS as G,PAIRS,VARIABLE,MATCH,changes
from .select import checks as required,power as enough
from .rules398 import orders
from .rules401 import FILES as BASE,attach,overlap
from .rules384 import detail as describe

GROUPS=[*G,('H',)]
FILES=(*BASE,'rules401.py','../series03/rules161.py')


def prior(p,src):
    v=np.log(p.close[:,:,45]/p.market[:,45,3,None])
    delta=v-lag(v)
    deep=(src.scale>0)&(src.shock<-2.5*src.scale)
    weak=deep&(lag(deep)==1)&(delta<=0)
    full=np.isfinite(delta+lag(delta))&(src.scale>0)&(lag(src.scale)>0)
    return [lag(w)==1 for w in (src.signal,weak,full&~src.signal)]


def relative(p,h,v):
    y=p.close[:,:,h-9:h-3]/p.market[:,None,h-9:h-3,3]
    o=v[3]/p.market[:,h-3,0,None]
    c=v[4]/p.market[:,h-1,3,None]
    return departure(p,h,v)&(y.min(2)<=o)&(o<=y.max(2))&(c<y.min(2))


def calendars(p,src):
    a,b,c=prior(p,src)
    z=choose(p,dict(T=departure,C=relative))
    z['A'],z['B'],z['C']=z['T']*a,z['T']*b,z['C']*c
    return z


def rules(p):
    src=recovery(p)
    r=orders(p,calendars(p,src))
    h=order(p,src.shock,src.scale,src.signal,62)
    return attach(p,r,'H',h,np.where(src.signal,46,2),1)


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    old={(r['day']+1,r['j']):r for r in b['H'] if r['q']}
    for k in 'ABCT':
        x=b[k]
        totals=np.zeros((2,3),np.int64)
        for r in x[x['q']>0]:
            s=old.get((r['day'],r['j']))
            if s is not None:
                totals[int(r['day']>=p.split)]+=[1,r['net'],s['net']]
        extra[k].update(overlap=overlap(p,x,b['H']),yesterday=totals/[1,100,100],
                        H=changes(p,x,b['H'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(required(k,s),prior_h=min(t['H']['scaled'])>0,apart=min(t['overlap'][:,4])>0)


def power(k,s):
    return enough(k,s) and coverage(s,'H')
