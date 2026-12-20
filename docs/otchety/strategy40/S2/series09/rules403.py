"""Yesterday's final continuous hour anchored before the first continuous open."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from book import cents
from series06.rules260 import source,broad,high,FILES as OLD
from .corridor import install,preparation,coverage
from .select import GROUPS as G,PAIRS,VARIABLE,MATCH,early,changes
from .select import checks as required,power as enough
from .rules384 import detail as describe
from .rules401 import FILES as BASE,attach,overlap

GROUPS=[*G,('M',)]
FILES=(*BASE,'rules401.py','verify_morning.py','test_morning.py',
       '../series06/rules260.py','../series06/verify_pause.py',
       *('../series06/'+v if '/' not in v else v for v in OLD))


def prior(p):
    z=np.roll(p.close[:,:,47:53],1,axis=0)
    z[0]=np.nan
    return z.min(2),np.median(z,axis=2),z.max(2)


def windows(p):
    l,m,r=prior(p)
    for h in (4,7,10):
        c=p.close[:,:,h-1]
        ok=p.present[:,:,h-3:h].all(2)&(c<l)&(m-c>r-l)&(100*c<99*m)
        yield h,ok


def calendar(p):
    l,m,r=prior(p)
    a,b,c,t=[np.zeros_like(l,int) for _ in range(4)]
    for h,ok in windows(p):
        t[ok&(t==0)]=h
        start=p.open[:,:,h-3]
        a[ok&(a==0)&(l<=start)&(r>=start)]=h
        if h==4:
            top=p.close[:,:,1:4].max(2)
            b[ok&(top<l)&(top<p.close[:,:,0])]=h
        else:
            back=(p.close[:,:,1:h-3]>=l[:,:,None]).any(2)
            c[ok&(c==0)&(p.open[:,:,1]<l)&back]=h
    return dict(A=a,B=b,C=c,T=t)


def schedule(p,z,current=''):
    d,j=np.indices(z['T'].shape)
    n=d-p.first+7*j
    z['W']=np.where(n%24==0,4+3*((n//24)%3),0)
    out=install(p,z,early,slots=())
    old=prior(p)
    for k,r in out.items():
        band=old if k not in current else tuple(fn(p.close[:,:,1:7],axis=2) for fn in (np.min,np.median,np.max))
        l,m,u=[np.where(r.signal,v,np.nan) for v in band]
        c=np.take_along_axis(p.close,(p.entries[k]-1)[:,:,None],axis=2)[:,:,0]
        c=np.where(r.signal,c,np.nan)
        p.band[k]=(l,m,u,c)
        r.accept,r.shock,r.reference,r.scale=r.signal&np.isfinite(c),c-m,m,u-l
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        i,j=p.first+a['day'],a['j']
        t=z['T'][i,j]
        a['initial']=0 if k=='W' or t>z[k][i,j] else t
    p.prepare=prepare
    return out


def morning(p):
    src=source(p)[0]
    strong=broad(p)['A'].accept|high(p)['B'].accept
    return replace(src,anchor=np.where(src.signal&~strong,62,224))


def rules(p):
    src=morning(p)
    return attach(p,schedule(p,calendar(p)),'M',src,np.full_like(src.signal,2,int),4)


def chain(p,x):
    sums=np.zeros((2,4),np.int64)
    for r in x[x['q']>0]:
        d,j=int(r['day']),r['j']
        i=d+p.first
        old,o=p.close[i-1,j,52],p.open[i,j,1]
        if np.isfinite(old+o):
            old,o,buy=map(lambda a:Decimal(str(a)),(old,o,r['o']))
            q=int(r['q'])
            sums[int(d>=p.split)]+=[1,cents(q*(o-old)),cents(q*(buy-o)),r['gross']]
    return sums/[1,100,100,100]


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABCT':
        extra[k].update(chain=chain(p,b[k]),overlap=overlap(p,b[k],b['M']),
                        M=changes(p,b[k],b['M'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(required(k,s),morning=min(t['M']['scaled'])>0,apart=min(t['overlap'][:,4])>0)


def power(k,s):
    return enough(k,s) and coverage(s,'M')
