"""One chronological calendar, four independent cash ledgers."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from series06.rules260 import broad,high
from series06.rules258 import source as morning
from series06.rules291 import GROUP
from .orders import source
from .rules335 import block,recovery,install,create,fall,changes,coverage,MATCH,VARIABLE,FILES as OLD

FILES=(*OLD,'rules335.py','../series06/rules291.py','../series06/rules276.py','../rules81.py',
       '../series04/verify_path.py')
PAIRS=[(k,'T',0.) for k in 'ABC']
GROUPS=[(k,) for k in 'ABCT']


def sources(p):
    m=morning(p)[0]
    strong=broad(p)['A'].accept|high(p)['B'].accept
    day,h=source(p)
    rare=recovery(p)
    late=create(p,dict(U=fall(p,49,51)),51)['U']
    return {1:(replace(m,signal=strong),2),2:(day,h),
            3:(replace(rare,signal=block(p,rare.signal,1)),46),4:(late,51)}


def calendar(p,src,order=(1,2,3,4)):
    shape=src[1][0].signal.shape
    index=np.zeros(shape,int)
    first=np.full(shape[1],p.first)
    for i in range(p.first,len(index)):
        for flag in order:
            horizon=1 if flag==3 else 4
            if i+horizon>=len(index):
                continue
            active=(first<=i)&src[flag][0].signal[i]
            index[i,active]=flag
            first[active]=i+horizon+1
    return index


def size(p,k,i,j):
    t=int(p.entries[k][i,j])
    agents=np.flatnonzero((p.entries[k][i]==t)&(p.origin[k][i]>0))
    n=len(agents)
    if k=='A':
        peers=agents[GROUP[agents]==GROUP[j]]
        amounts=cap(p,t)[i,peers]
        best=peers[np.argmax(np.where(np.isfinite(amounts),amounts,-np.inf))]
        return n,float(j==best)
    if k=='B':
        return n,(1000000//n)/1000000
    return n,.5 if k=='C' and t<46 else 1.


def prepare(p,k,r,cfg,earlier):
    i,j=p.first+r['day'],r['j']
    r['origin'],r['release'],r['episode']=p.origin[k][i,j],p.release[k][i,j],r['day']
    r['cohort'],r['effective']=size(p,k,i,j)


def setup(p,src):
    index=calendar(p,src)
    due=np.where(index==3,62,224)
    end=np.arange(len(index))[:,None]-p.first+due//54
    mapping=lambda x:dict.fromkeys('ABCT',x)
    r=install(p,src,(mapping(index),mapping(due),mapping(end)))
    p.extra_fields.append(('cohort','i2'))
    p.prepare=prepare
    return r


def rules(p):
    return setup(p,sources(p))


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        z=extra[k]=dict(counts=[((x['origin']==h)&(x['q']>0)).sum() for h in range(1,5)],
             pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,5)],
             simultaneous=(x['cohort']>1).sum(),partial=(x['effective']<1).sum())
        if k!='T':
            z.update(changes(p,x,b['T'],cfg))
            change=x['q']!=b['T']['q']
            z['changed']=[(change&m).sum() for m in (x['day']<p.split,x['day']>=p.split)]
    return extra


def checks(k,s):
    t=s['base']
    x,y=t['arms'][k],t['arms']['T']
    def overload(h,l):
        a=s[h]['arms'][l]
        return a['over_buy']+a['over_sell']
    return dict(relative=min(t['extra'][k]['scaled'])>0,
                pressure=all(overload(h,k)<=overload(h,'T') for h in ('base','m50','m100')),
                risk=x['drawdown_pct']<y['drawdown_pct'] and x['annual_pct']>=y['annual_pct']
                     and x['exposure_pct']<y['exposure_pct'])


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'T') and min(t['paired'])>=20 and min(t['changed'])>=10
