"""One fixed-size opening attempt. Guard determined at the end of the prior bar."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from book import charge,price
from series06.rules268 import conditions,choose,FILES as OLD
from series04.rules180 import scale,normalized

FILES=tuple('../series06/'+v if '/' not in v else v for v in OLD)
VARIABLE=True
GROUPS=[tuple('ABCDT')]
PAIRS=[(k,'T',0.) for k in 'ABC']


def source(p):
    z,s,_,cases=conditions(p)
    p.entries={}
    r=choose(p,'D',z,s,cases[0])
    return r,p.entries['D']


def submit(p,key,i,j,k,budget,lot,cfg,row):
    e=int(p.entries[key][i,j])
    assert e+cfg.delay==k and 1<=e<=51
    previous=p.close[i,j,e-1]
    assert np.isfinite(previous) and previous>0
    guard=Decimal(str(previous))*Decimal('1.005')
    q=int(budget//(price(guard,cfg.bp)*lot))*lot
    row['posted'],row['guard']=q,float(guard)
    if not q:
        row['status']='sub_lot'
        return None
    if not p.present[i,j,k]:
        row['status']='no_open'
        return None
    x=p.open[i,j,k]
    if Decimal(str(x))>guard:
        row['status']='guard'
        return None
    return x,price(x,cfg.bp),q


def install(p,src,times,filters=None):
    p.extra_fields=[('posted','i8'),('guard','f8')]
    p.market_only=True
    p.submit=submit
    p.entries={}
    result={}
    for key,time in times.items():
        e=p.entries[key]=np.where(src.signal,time,2).astype(int)
        assert e.min()>=1 and e.max()<=51
        available=np.isfinite(np.take_along_axis(p.close,(e-1)[:,:,None],2)[:,:,0])
        allow=src.signal.copy()
        if key!='D':
            allow&=available
        if filters and key in filters:
            allow&=filters[key]
        result[key]=replace(src,accept=allow)
    return result


def compare(p,x,y,cfg):
    for field in ('day','j'):
        assert np.array_equal(x[field],y[field])
    left=x['q']>0
    right=y['q']>0
    both=left&right
    changed=both&(x['buy']!=y['buy'])
    clean=both&~(x['over_in']|x['over_out']|y['over_in']|y['over_out'])
    quote=np.zeros(len(x),np.int64)
    for idx in np.flatnonzero(both):
        a,b=x[idx],y[idx]
        assert a['sell']==b['sell'] and a['x']==b['x']
        q=int(min(a['q'],b['q']))
        def debit(r):
            return sum(charge(q,price(r['o'],0 if r['route']=='limit' else cfg.bp)))
        quote[idx]=debit(b)-debit(a)
    delta=x['net']-y['net']
    def split(t):
        return [v.sum()/100 for v in np.split(t,[np.searchsorted(x['day'],p.split)])]
    def counts(t):
        return [(t&m).sum() for m in (x['day']<p.split,x['day']>=p.split)]
    size=np.where(both,delta-quote,0)
    plus=np.where(left&~right,x['net'],0)
    minus=np.where(right&~left,y['net'],0)
    assert np.array_equal(quote+size+plus-minus,delta)
    return dict(paired_raw=counts(both),shifted=counts(changed),quote=split(quote),
                size=split(size),plus=split(plus),minus=split(minus),
                extra_left=counts(left&~right),extra_right=counts(right&~left),
                clean=split(np.where(clean,delta,0)),clean_pairs=counts(clean),
                scaled=normalized(scale(p,x),scale(p,y)))


def parts(p,b,arr,cfg,pairs=PAIRS):
    extra={}
    compare_to=dict((k,h) for k,h,_ in pairs)
    for k,x in b.items():
        yes=x['q']>0
        if k!='D':
            assert np.array_equal(x['q'][yes],x['posted'][yes])
            assert (x['o'][yes]<=x['guard'][yes]).all()
        extra[k]=dict(refused=(x['status']=='guard').sum(),
                      no_open=(x['status']=='no_open').sum(),
                      unposted=(x['status']=='filter').sum(),
                      debit=x['debit'].sum()/100)
        if k in compare_to or k=='T':
            ref=compare_to.get(k,'D')
            extra[k].update(compare(p,x,b[ref],cfg))
    return extra


def coverage(s,keys):
    for h in keys:
        v=s['extra'][h]
        if min(v['indices'])<20 or v['missing']>.05*v['count']:
            return False
    return True
