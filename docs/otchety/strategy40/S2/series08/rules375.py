"""One reservation per name. Select L or M without consulting the later guard."""
from dataclasses import replace
import numpy as np
from series06.rules292 import build
from series07.rules333 import FILES as OLD,broad,high,source,changes
from series07.rules332 import block,later,evening,source as day
from series07.orders import VARIABLE,submit,coverage
from .combined import overlap,FILES as PRIOR

FILES=(*PRIOR,*('../series07/'+v if '/' not in v else v for v in OLD),
       '../series07/rules333.py','verify_merge.py','test_merge.py')
KEYS='ABCTUVW'
PAIRS=list(zip('ABC','TVV',[0.]*3))
GROUPS=[(k,) for k in KEYS]
MATCH=False


def prepare(p,k,r,cfg,earlier):
    d,j=int(r['day']),r['j']
    i=p.first+d
    r['origin'],r['release']=p.origin[k][i,j],d+4
    r['trigger_day']=p.trigger[k][i,j]
    r['nday']=d-1 if r['origin']==1 else p.first_seen[i,j]


def install(p,first,s,src,n):
    m=first.signal
    dates=block(p,src.signal,8)
    shift=lambda a:np.roll(a,4,0)
    late=replace(src,**{v:shift(getattr(src,v)) for v in ('reference','scale','shock')})
    l=shift(dates)&(p.close[:,:,1]<late.reference)
    y=np.roll(p.close[:,:,45],1,0)
    residual=np.zeros_like(l)
    for h in range(1,5):
        residual|=np.roll(dates,h,0)&(y<np.roll(src.reference,h,0))
    p.first_seen=np.full(l.shape,-1,int)
    for i,j in zip(*np.where(dates)):
        t=later(n,i,j)
        if t>=0:
            p.first_seen[i+4,j]=t-p.first
    use=block(p,m|l,4)
    a=np.where(use,1+l,0)
    b=np.where(use,2-m,0)
    indices=dict(A=a,B=b,C=b,T=a,U=block(p,m,4).astype(int),V=b,W=2*block(p,l,4))
    p.dual,p.reduce=use&m&l,(b==1)&s&residual
    due={}
    for k,index in indices.items():
        one=(index==1)&~s
        if k=='C':
            one|=p.reduce
        due[k]=np.where((index>0)&((k in 'TV')|one),62,224)
    end=np.broadcast_to(np.arange(len(m))[:,None]-p.first+4,m.shape)
    out=build(p,{1:(first,2),2:(late,8)},indices,due,dict.fromkeys(KEYS,end))
    p.market_only,p.submit,p.prepare,p.trigger=True,submit,prepare,{}
    p.extra_fields.extend([('posted','i8'),('guard','f8'),('nday','i4'),('trigger_day','i4')])
    for k,index in indices.items():
        r=out[k]
        ok=np.isfinite(np.take_along_axis(p.close,(p.entries[k]-1)[:,:,None],2)[:,:,0])
        out[k]=replace(r,accept=r.signal&ok)
        p.trigger[k]=np.where(r.signal,end-4-np.where(index==1,1,4),-1)
    return out


def rules(p):
    first=source(p)[0]
    s=broad(p)['A'].accept|high(p)['B'].accept
    return install(p,first,s,day(p)[0],block(p,evening(p)[2],5))


def detail(p,b,arr,cfg):
    extra={'W':dict(hours=overlap(p,b['W'],b['U']))}
    for k,r,_ in PAIRS:
        x=b[k]
        z=extra[k]=changes(p,x,b[r],cfg)
        v=x[x['q']>0]
        codes=v['origin']
        rows=v['day']+p.first,v['j']
        flags=[codes==2,p.dual[rows],p.reduce[rows],v['due']==224,(codes==2)&(v['nday']>=0)]
        a=np.zeros((2,5,2),np.int64)
        for h,mask in enumerate(flags):
            for m,part in enumerate((v['day']<p.split,v['day']>=p.split)):
                a[m,h]=[(mask&part).sum(),v['net'][mask&part].sum()]
        z.update(effects=a/[1,100],comparison=z['scaled'])
        for key in 'UW'+dict(A='',B='A',C='B')[k]:
            z[key]=changes(p,x,b[key],cfg)
            z[key]['money']=[t.sum()/100 for t in np.split(arr[k]['net']-arr[key]['net'],[p.split])]
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['scaled'])>0,**{key:min(*t[key]['scaled'],*t[key]['money'])>0
                for key in 'UWABC' if key in t})


def power(k,s):
    v=s['extra'][k]
    a=v['effects']
    return (coverage(s,KEYS) and min(v['paired'])>=20 and min(a[:,3,0])>=10
            and min(a[:,'ABC'.index(k),0])>=10)
