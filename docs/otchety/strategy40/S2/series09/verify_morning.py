"""Reconcile yesterday's levels and morning fills with independent price arithmetic."""
from copy import copy
from fractions import Fraction
import numpy as np
from audit import integer
from series05.verify import confirm
from series05.verify_loss import hits
from series06.verify_pause import original_group
from series07.verify_final import flow_check
from series08.verify_horizon import earliest_net
from .verify_prices import prepare
from .verify_select import with_timing,partition
from .verify_external import joined


def clocks(p):
    times={k:np.zeros(p.present.shape[:2],int) for k in 'ABCT'}
    for t in (10,7,4):
        x=np.sort(p.close[:-1,:,47:53],axis=2)
        y=p.close[1:,:,t-3:t]
        m=(x[:,:,2]+x[:,:,3])/2
        ok=(np.isfinite(x).all(2)&np.isfinite(y).all(2)&(x[:,:,0]>y[:,:,2])&
            (99*m>100*y[:,:,2])&(m-y[:,:,2]>x[:,:,5]-x[:,:,0]))
        for i,j in zip(*np.where(ok)):
            low=x[i,j,0]
            c=p.close[i+1,j]
            o=p.open[i+1,j]
            flags=(low<=o[t-3]<=x[i,j,5],t==4 and all(v<low and v<c[0] for v in c[1:4]),
                   o[1]<low and any(v>=low for v in c[1:t-3]),True)
            for k,yes in zip('ABCT',flags):
                if yes:
                    times[k][i+1,j]=t
    return times


def chain(p,x):
    result=np.zeros((2,4),np.int64)
    for r in x:
        if not r['q']:
            continue
        i,j=p.first+int(r['day']),r['j']
        levels=[p.close[i-1,j,52],p.open[i,j,1],p.open[i,j,r['buy']],
                p.open[i+r['sell']//54,j,r['sell']%54]]
        if not np.isfinite(levels).all():
            continue
        cost=[int(r['q'])*Fraction(str(x)) for x in levels]
        result[int(r['day']>=p.split)]+=[1,*[(integer(b-a) if b>=a else -integer(a-b)) for a,b in zip(cost,cost[1:])]]
    return result/[1,100,100,100]


def verify(p,sig,calendar,current=''):
    w=calendar['W']=np.zeros_like(calendar['T'])
    for j in range(17):
        for d in range((-7*j)%24,len(p.days),24):
            w[p.first+d,j]=4+3*(((d+7*j)//24)%3)
    # Append only prior continuous closes at columns 54…59 for the price-level check.
    shadow=copy(p)
    old=np.full_like(p.close[:,:,:6],np.nan)
    old[1:]=p.close[:-1,:,47:53]
    shadow.close=np.concatenate((p.close,old),axis=2)
    ref={k:np.full_like(w,10 if k in current else 63) for k in calendar}
    entry=prepare(shadow,sig,calendar,lambda p,k,i,j,b,t,cfg:b+6,ref)
    def attempted(*args):
        hit=shadow.attempted(*args)
        if hit:
            p.quick=shadow.quick
        return hit
    p.attempted,p.submitted=attempted,shadow.submitted
    def prove(b,v,cfg):
        shadow.prove_pairs(b,v,cfg)
        for k,r in b.items():
            t=calendar['T'][p.first+r['day'],r['j']]
            assert np.array_equal(r['initial'],np.where((t<=r['buy']-cfg.delay)&(k!='W'),t,0))
            if k=='W':
                continue
            assert np.array_equal(partition(p,r,b['T']),v[k]['composition'])
            assert np.array_equal(chain(p,r),v[k]['chain'])
            if k in 'ABC':
                for key in 'TW':
                    h=v[k][key]
                    flow_check(p,r,b[key],h,cfg)
                    a=earliest_net(r,p.split)-earliest_net(b[key],p.split)
                    assert [a/100,(r['net'].sum()-b[key]['net'].sum()-a)/100]==h['cash']
    p.prove_pairs=prove
    return with_timing(p,entry,'T','ABC')


def verify403(p,sig):
    z,s,u=hits(p)
    same=original_group(p,u)
    confirm(p,sig,'M',z,s,u,deadline=np.where(u&~same,62,224)[p.first:])
    entry=verify(p,sig,clocks(p))
    entry['M']=np.full_like(entry['T'],2)
    assert np.array_equal(entry['M'],sig['Mentry'])
    def extra(b,v,cfg):
        for k in 'ABCT':
            flow_check(p,b[k],b['M'],v[k]['M'],cfg)
    return joined(p,entry,'M',4,extra)


def verify404(p,sig):
    from .verify_prices import standard
    today=10*standard(p,10)
    hours=clocks(p)['T']
    z={k:np.zeros_like(hours) for k in 'ABC'}
    for i in range(1,len(hours)):
        t,y=p.calendar[i],p.calendar[i-1]
        a=(t.date()-y.date()).days
        if a==1:
            z['A'][i]=hours[i]
        if y.weekday()==4 and t.weekday()==0 and a==3:
            z['B'][i]=hours[i]
        if a>=4:
            z['C'][i]=today[i]
    entry=verify(p,sig,dict(z,T=hours,U=today),'CU')
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            t=v[k]['U']
            flow_check(p,b[k],b['U'],t,cfg)
            a=earliest_net(b[k],p.split)-earliest_net(b['U'],p.split)
            assert [a/100,(b[k]['net'].sum()-b['U']['net'].sum()-a)/100]==t['cash']
    p.prove_pairs=prove
    return entry
