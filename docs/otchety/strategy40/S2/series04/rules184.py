"""One matched decision per original event. Equal calendar exit, unequal entry."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .longbook import block,order,GROUPS,PAIRS
from .rules181 import week,lag
from .rules182 import path

FILES=('rules180.py','rules181.py','rules182.py')


def source(p):
    z,s,u=week(p)[0]
    _,b,_,m=path(p.close[:,:,45])
    return z,s,block(p,u&m,5)&b


def choose(y,v,i,j,level):
    t=np.arange(i+1,i+4)
    e=y[t,j]
    for ok in (e>y[t-1,j],e>=level,(v[t,j]>=v[t-1,j])&(e<level)):
        where=np.flatnonzero(ok)
        yield t[where[0]] if len(where) else i+3,bool(len(where))


def rules(p):
    z,s,e=source(p)
    y=p.close[:,:,45]
    bound=lag(y,5)*np.exp(past(z,60,120)-2*s)
    v=np.log(y/p.market[:,45,3,None])
    schedules={k:(np.zeros_like(e),np.zeros_like(e),np.full(e.shape,278)) for k in 'ABC'}
    for i,j in zip(*np.where(e)):
        for (f,a,d),(t,ok) in zip(schedules.values(),choose(y,v,i,j,bound[i,j])):
            f[t,j]=True
            a[t,j]=ok
            d[t,j]-=54*(t-i)
    result={k:replace(order(p,z,s,f,d),accept=a) for k,(f,a,d) in schedules.items()}
    result['D']=order(p,z,s,e,278)
    return result


def compare(p,x,y):
    # Reconnect delayed attempts to successive original events within each name.
    left=np.lexsort((x['day'],x['j']))
    right=np.lexsort((y['day'],y['j']))
    x,y=x[left],y[right]
    assert np.array_equal(x['j'],y['j'])
    delay=x['day']-y['day']
    assert np.all((delay>=0)&(delay<=3))
    live=(x['q']>0)&(y['q']>0)
    assert np.all(x['sell'][live]+54*delay[live]==y['sell'][live])
    assert np.array_equal(x['x'][live],y['x'][live])
    def value(r):
        a=r[live]
        d=a['day']+p.first
        index=p.market[d+a['sell']//54,a['sell']%54,0]/p.market[d,a['buy'],0]-1
        return a['net']/a['debit']-index
    w=np.minimum(x['debit'][live],y['debit'][live])
    diff=w*(value(x)-value(y))/100
    half=y['day'][live]<p.split
    masks=[a&np.isfinite(diff) for a in (half,~half)]
    spent=(x['o'][live]-y['o'][live])*np.minimum(x['q'][live],y['q'][live])
    return dict(paired=[m.sum() for m in masks],equal=[diff[m].sum() for m in masks],
                price=spent.sum(),matched=(x['net']-y['net'])[live].sum()/100,
                other=(x['net']-y['net'])[~live].sum()/100)


def detail(p,b,arr,cfg):
    return {k:compare(p,b[k],b['D']) for k in 'ABC'}
