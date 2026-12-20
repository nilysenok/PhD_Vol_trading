"""One evening decision after observing the morning outcome and any realized sale."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from series04.longbook import fill,block
from series04.rules180 import scale,normalized
from series06.rules260 import broad,high,FILES as MORE
from series06.rules258 import source
from series06.rules292 import merge,build
from .late import fall,create,VARIABLE,MATCH,coverage,FILES as OLD
from .orders import submit

FILES=(*OLD,*('../series06/'+v if '/' not in v else v for v in MORE),'../series06/rules260.py','../series06/rules292.py',
       '../series06/verify_pause.py','../series06/verify_mix.py')
GROUPS=[tuple('BCT'),('A',),('U',)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def choices(p,m,s,e):
    assert not (s&~m).any()
    a=merge(p,s,e)
    c=m.astype(int)
    extra=np.zeros_like(m)
    extra[2:]=(m&~s)[:-2]&e[2:]
    assert not (extra&m).any()
    c[extra]=3
    return dict(A=a,B=m.astype(int),C=c,T=m.astype(int),U=2*block(p,e,4))


def prepare(p,k,r,cfg,earlier):
    d,j=int(r['day']),r['j']
    flag=int(p.origin[k][p.first+d,j])
    r['origin'],r['release']=flag,p.release[k][p.first+d,j]
    r['episode']=d-2 if flag==3 else d
    r['effective']=1
    if flag==3:
        first,=earlier[(earlier['day']==d-2)&(earlier['j']==j)]
        r['effective']=int(first['q']>0 and first['sell']//54==1)


def secondary(p,k,r,rule,cfg,cash,weights):
    if k!='B':
        return rule.entry
    i,j=p.first+r['day'],r['j']
    r['primary'],r['frozen'],r['first_posted']=r['buy'],r['limit'],r['posted']
    r['first_guard'],r['reason']=r['guard'],r['status']
    r['expired']=int(r['buy']+1) if r['posted'] else 0
    if r['status']!='guard' or not p.evening[i,j]:
        return rule.entry
    assert r['posted'] and not r['q'] and 0<r['expired']<51
    r['retry']=51+cfg.delay
    r['posted']=r['guard']=0
    p.ceiling=lambda p,k,i,j,cfg,v:np.minimum(v,cap(p,2+cfg.delay,cfg.upper)[i,j])
    p.entries[k][i,j]=51
    later=replace(rule,entry=51,anchor=p.full)
    fill(p,r,later,cfg,cash,cap(p,51+cfg.delay,cfg.upper),weights,k)
    p.entries[k][i,j]=2
    del p.ceiling
    assert r['limit']<=r['frozen']
    return 51


def setup(p,first,s,e):
    m=first.signal
    v=create(p,dict(U=e),51)['U']
    src={1:(first,2),2:(v,51),3:(v,51)}
    codes=choices(p,m,s,e)
    due,release={},{}
    p.full=np.full(m.shape,224)
    p.evening=e
    for k,index in codes.items():
        due[k]=np.where((index==1)&~s,62,np.where(index==3,116,224))
        release[k]=np.arange(len(index))[:,None]-p.first+np.where(index==3,2,4)
    rules=build(p,src,codes,due,release)
    p.prepare,p.secondary,p.adjust,p.submit=prepare,secondary,True,submit
    p.market_only=True
    p.extra_fields.extend([('episode','i4'),('effective','i1'),('posted','i8'),('guard','f8'),
                       ('primary','i2'),('frozen','i8'),('first_posted','i8'),('first_guard','f8'),
                       ('expired','i2'),('reason','U12'),('retry','i2')])
    return rules


def rules(p):
    first=source(p)[0]
    s=broad(p)['A'].accept|high(p)['B'].accept
    return setup(p,first,s,fall(p,49,51))


def changes(p,x,y,cfg):
    from book import price,charge
    term=np.zeros(2,np.int64)
    right={(r['day'],r['j'],r['buy']):r for r in y if r['q']}
    totals=np.zeros((2,6),np.int64)
    for r in x[x['q']>0]:
        a=totals[int(r['day']>=p.split)]
        old=right.pop((r['day'],r['j'],r['buy']),None)
        if old is None:
            a[:2]+=[1,r['net']]
        else:
            assert r['o']==old['o']
            q=int(min(r['q'],old['q']))
            def credit(row):
                value,fee=charge(q,price(row['x'],-cfg.bp))
                return value-fee
            term[int(r['day']>=p.split)]+=credit(r)-credit(old)
            a[2:4]+=[1,r['net']-old['net']]
    for old in right.values():
        totals[int(old['day']>=p.split),4:]+=[1,old['net']]
    assert totals[:,1].sum()+totals[:,3].sum()-totals[:,5].sum()==x['net'].sum()-y['net'].sum()
    return dict(term=term/100,size=(totals[:,3]-term)/100,flow=totals[:,::2],amount=totals[:,1::2]/100,
                scaled=normalized(scale(p,x),scale(p,y)))


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x=b[k]
        yes=(x['q']>0)&(x['buy']>=51)
        halves=x['day']<p.split,x['day']>=p.split
        extra[k]=dict(late_count=[(yes&m).sum() for m in halves],
              late_net=[x['net'][yes&m].sum()/100 for m in halves],again=(x['retry']>0).sum(),
              first_guard=(x['reason']=='guard').sum(),
              morning=changes(p,x,b['T'],cfg),evening=changes(p,x,b['U'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    def positive(v):
        return min(v['scaled'])>0 and min(a+b-c for a,b,c in v['amount'])>0
    return dict(relative=positive(t['morning']),evening=positive(t['evening']))


def power(k,s):
    return coverage(s,'TU') and min(s['extra'][k]['late_count'])>=10
