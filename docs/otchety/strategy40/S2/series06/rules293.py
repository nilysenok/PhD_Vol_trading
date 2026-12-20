"""Only earlier reservations can bar an independent intraday shock."""
import numpy as np
from book import price,charge
from series04.rules178 import recovery,FILES as PRIOR
from series04.rules179 import rules as original
from series04.rules180 import scale,normalized
from .rules292 import sources,build,detail as history,coverage,MATCH,VARIABLE,PAIRS,spans,FILES as OLD
FILES=(*OLD,*PRIOR,'rules292.py','../series04/rules178.py')
GROUPS=[tuple('ABCDTU')]


def recent(events,n):
    out=np.zeros_like(events)
    for lag in range(1,n+1):
        out[lag:]|=events[:-lag]
    return out


def wait(first,late):
    book=np.zeros_like(first)
    due=np.full(first.shape,224)
    for i,j in zip(*np.where(first)):
        for t in range(i,i+4):
            if late[t,j]:
                book[t,j]=True
                due[t,j]=54*(i+4-t)+8
                break
    return book,due


def execute(p,key,i,j,o,q,cost,cfg,limit):
    if key=='U' and not p.close[i+1,j,1]<p.close[i+1,j,0]:
        return 56
    return limit


def rules(p):
    src=sources(p)
    src[3]=(original(p)['B'],46)
    t,d,u=(src[k][0].signal for k in (1,2,3))
    a=d&~recent(u,5)
    b,deadline=wait(t,d)
    c=d&recent(recovery(p).signal,20)
    due={k:np.full(d.shape,278 if k=='U' else 224) for k in 'ACDTU'}
    due['B']=deadline
    p.execute=execute
    return build(p,src,dict(A=2*a,B=2*b,C=2*c,D=2*d,T=t,U=3*u),due)


def outside(p,x,y):
    start,end=spans(p,y[y['q']>0])
    count=np.zeros(2,int)
    value=np.zeros(2,np.int64)
    for r in x[x['q']>0]:
        d,j=int(r['day']),r['j']
        h,t=divmod(r['sell'],54)
        if all(max(start[d+n,j],r['buy'] if n==0 else 0)>=min(end[d+n,j],t if n==h else 54)
               for n in range(h+1)):
            a=int(d>=p.split)
            count[a]+=1
            value[a]+=r['net']
    return dict(apart=count,outside=value/100)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['U']
    for k in 'ABC':
        extra[k].update(**outside(p,b[k],ref),evening=normalized(scale(p,b[k]),scale(p,ref)))
    early=(ref['q']>0)&(ref['sell']<108)
    extra['U'].update(short_count=early.sum(),short_net=ref['net'][early].sum()/100)
    t={(r['day']+4,r['j']):r for r in b['T'] if r['q']}
    savings=np.zeros(2,np.int64)
    count=np.zeros(2,int)
    for r in b['B']:
        if not r['q']:
            continue
        v=t.get((r['day']+r['sell']//54,r['j']))
        if v is not None:
            assert r['x']==v['x']
            q=int(min(r['q'],v['q']))
            h=int(v['day']>=p.split)
            count[h]+=1
            savings[h]+=sum(charge(q,price(v['o'],cfg.bp)))-sum(charge(q,price(r['o'],cfg.bp)))
    extra['B'].update(shared=count,savings=savings/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,other=min(t['right']['scaled'])>0,
                evening=min(t['evening'])>0,separate=k!='A' or min(t['outside'])>0,
                price=k!='B' or min(t['savings'])>0)


def power(k,s):
    return coverage(s,'DTU') and (k!='B' or min(s['extra'][k]['shared'])>=20)
