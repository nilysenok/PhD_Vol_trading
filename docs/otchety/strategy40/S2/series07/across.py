"""One record per original opportunity, cash only on the actual holding dates."""
from dataclasses import replace
import numpy as np
from book import charge,price
from series04.rules180 import normalized
from .orders import install


def tag(p,key,row,cfg,earlier):
    row['trigger_day']=p.trigger[key][p.first+row['day'],row['j']]


def move(p,src,times,delayed,filters=None):
    rows={}
    p.entries={}
    p.trigger={}
    p.prepare=tag
    i,j=np.where(src.signal)
    for k,t in times.items():
        area=src.signal.shape
        def use(x):
            return np.broadcast_to(x,area)[i,j]
        gap=use(delayed.get(k,0)).astype(int)
        assert np.isin(gap,[0,1,2]).all()
        dest=(i+gap,j)
        active=np.zeros(area,bool)
        active[dest]=True
        assert active.sum()==len(i)
        def shifted(x,default):
            z=np.full(area,default)
            z[dest]=use(x)
            return z
        p.trigger[k]=shifted(np.arange(len(active))[:,None]-p.first,-1)
        fields={field:shifted(getattr(src,field),np.nan) for field in ('reference','shock','scale')}
        r=replace(src,signal=active,accept=active,anchor=shifted(224-54*np.broadcast_to(delayed.get(k,0),area),224),
                  **fields)
        f={k:shifted(filters[k],False)} if filters and k in filters else {}
        entries=p.entries
        rows.update(install(p,r,{k:shifted(t,2)},f))
        entries.update(p.entries)
        p.entries=entries
    p.extra_fields.append(('trigger_day','i4'))
    return rows


def ordered(b):
    v=b[np.lexsort((b['j'],b['trigger_day']))]
    assert len(set(zip(v['trigger_day'],v['j'])))==len(v)
    return v


def residual(p,x):
    i,j=x['day']+p.first,x['j']
    result=np.full(len(x),np.nan)
    m=x['q']>0
    d,h=np.divmod(x['sell'][m],54)
    a=p.market[i[m],x['buy'][m],0]
    b=p.market[i[m]+d,h,0]
    result[m]=(x['net'][m]-x['debit'][m]*(b/a-1))/100
    return result


def compare(p,x,y,cfg):
    assert np.array_equal(x['trigger_day'],y['trigger_day']) and np.array_equal(x['j'],y['j'])
    left=x['q']>0
    right=y['q']>0
    both=left&right
    diff=(both&((x['day']!=y['day'])|(x['buy']!=y['buy'])|(x['q']!=y['q'])))|(left!=right)
    shift=both&((x['day']!=y['day'])|(x['buy']!=y['buy']))
    mask=(x['trigger_day']<p.split,x['trigger_day']>=p.split)
    def count(z):
        return [(z&m).sum() for m in mask]
    def split(z):
        return [z[m].sum()/100 for m in mask]
    quote=np.zeros(len(x),np.int64)
    for i in np.flatnonzero(both):
        a,b=x[i],y[i]
        assert int(a['day'])*54+int(a['sell'])==int(b['day'])*54+int(b['sell']) and a['x']==b['x']
        q=int(min(a['q'],b['q']))
        quote[i]=sum(charge(q,price(b['o'],cfg.bp)))-sum(charge(q,price(a['o'],cfg.bp)))
    net=x['net']-y['net']
    size=np.where(both,net-quote,0)
    plus=np.where(left&~right,x['net'],0)
    minus=np.where(right&~left,y['net'],0)
    assert np.array_equal(quote+size+plus-minus,net)
    a,b=residual(p,x),residual(p,y)
    valid=np.isfinite(a+b)
    paid=np.minimum(x['debit'],y['debit'])
    equal=np.where(valid,paid*(a/x['debit'].clip(min=1)-b/y['debit'].clip(min=1)),0.)
    def sums(r,z):
        return np.array([[z[m].sum(),r['debit'][m].sum()/100] for m in (t&np.isfinite(z) for t in mask)])
    clean=both&~(x['over_in']|x['over_out']|y['over_in']|y['over_out'])
    return dict(paired=count(valid),equal=[equal[m].sum() for m in mask],changes=count(diff),
                shifted=count(shift),shared=count(both),scaled=normalized(sums(x,a),sums(y,b)),
                quote=split(quote),size=split(size),plus=split(plus),minus=split(minus),
                extra_left=count(left&~right),extra_right=count(right&~left),
                clean=split(np.where(clean,net,0)),clean_pairs=count(clean))


def crosses(p,x,u):
    original=x['trigger_day']
    actual=x['day']
    years=p.days.year.to_numpy()
    masks=(np.ones(len(x),bool),x['q']>0,(x['q']>0)&(u['q']>0))
    def count(flag):
        return [(flag&m).sum() for m in masks]
    return dict(years=count(years[original]!=years[actual]),
                halves_crossed=count((original<p.split)!=(actual<p.split)))


def parts(p,b,arr,cfg,pairs):
    orders={k:ordered(v) for k,v in b.items()}
    refs={k:d for k,d,_ in pairs}
    extra={}
    for k,x in orders.items():
        active=x['q']>0
        assert (x['day'][active]+x['sell'][active]//54==x['trigger_day'][active]+4).all()
        extra[k]=dict(refused=(x['status']=='guard').sum(),no_open=(x['status']=='no_open').sum(),
                      unposted=(x['status']=='filter').sum(),debit=x['debit'].sum()/100,
                      **crosses(p,x,orders['U']))
        if k in refs:
            extra[k].update(compare(p,x,orders[refs[k]],cfg),original=compare(p,x,orders['T'],cfg))
        elif k=='T':
            extra[k].update(compare(p,x,orders['D'],cfg))
    return extra
