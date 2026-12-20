"""Reconstruct strict and undetermined intrabar sales from the pre-order information."""
import numpy as np
from audit import integer,amount
from series07.verify_final import protected_fill
from series08.verify_horizon import earliest_net
from .verify_prices import prepare,standard,assignment


def decision(p,k,i,j,b,cfg,floor,center):
    t=-1
    for h in range(b,51):
        if (k in 'AU' or k in 'BW' and p.close[i,j,h]>p.open[i,j,b]
                or k=='T' and p.close[i,j,h]>=center or k=='C' and p.low[i,j,h]>center):
            t=h
            break
    if t<0 or k not in 'ABUW' or t+1+cfg.delay>50:
        due=t+1 if k in 'TC' and t>=0 else 51
        return t,0.,0,-1,False,due+cfg.delay
    price=floor if k in 'AU' else center
    start=t+1+cfg.delay
    for h in range(start,51):
        opening=p.open[i,j,h]
        if np.isfinite(opening) and (opening if k in 'UW' else p.high[i,j,h])>price:
            return t,price,start,h,opening<=price,start
    return t,price,start,-1,False,51+cfg.delay


def sale(r,funds,p,cfg,key,i,j,k,o,q,lot):
    a=amount(o,q,cfg.bp)
    b=amount(r['offer'],q,0)
    cost=integer(a)+integer(a/2000)
    net=integer(b)-integer(b/2000)-cost
    assert cost<=funds
    assert (r['debit'],r['credit'],r['net'],r['fee'])==(integer(a),integer(b),net,integer(a/2000)+integer(b/2000))
    gain=b-amount(o,q,0)
    assert r['gross']==(integer(gain) if gain>=0 else -integer(-gain))
    t=int(r['sell'])
    assert r['x']==r['offer'] and r['due']==r['early_due']==r['offer_due'] and k<r['due']<=t<=50
    assert r['status']=='recover' and not r['early_miss']
    assert not any([r['mark'],r['next_bars'],r['next_net']])
    assert not any(r[name].any() for name in ('future_net','future_bars','marks'))
    assert r['over_in']==(q*100>p.volume[i,j,k]*cfg.participation)
    assert r['over_out']==(q*100>p.volume[i,j,t]*cfg.participation)
    end=t+int(r['intrabar'])
    bars=np.isfinite(p.close[i,j])
    assert r['bars']==bars[k:end].sum()
    exposure=integer(a)/cfg.reserve*r['bars']/bars.sum()
    resid=net-integer(a)*(p.market[i,t,0]/p.market[i,k,0]-1)
    return np.array([net]),np.array([exposure]),resid


def paired(p,x,y,f,u,cfg,v):
    for name in ('buy','q','o','guard','limit','debit','posted','j','day'):
        for other in (y,f,u):
            assert np.array_equal(x[name],other[name])
    assert np.array_equal(x['net'][~x['intrabar']],u['net'][~x['intrabar']])
    early=earliest_net(x,p.split)-earliest_net(f,p.split)
    assert v['fixed']==[early/100,(x['net'].sum()-f['net'].sum()-early)/100]
    for h,valid in enumerate((x['day']<p.split,x['day']>=p.split)):
        mask=valid&(x['q']>0)
        a,b,c,z=[book[mask] for book in (x,y,f,u)]
        changed=(a['sell']!=b['sell'])|(a['x']!=b['x'])
        clean=~(a['over_in']|a['over_out']|b['over_out'])
        diff=a['net']-b['net']
        inside=a['intrabar']
        cost=0
        for r in a[a['passive']]:
            for side,bp in ((1,0),(-1,-cfg.bp)):
                cash=amount(r['x'],int(r['q']),bp)
                cost+=side*(integer(cash)-integer(cash/2000))
        values=[changed.sum(),diff.sum(),(a['offer']>0).sum(),a['passive'].sum(),inside.sum(),
                (a['net']-z['net']).sum(),cost,(a['net']-c['net']).sum(),diff[clean].sum(),
                diff[inside].sum(),a['net'][inside].sum(),(a['passive']&a['over_out']).sum()]
        assert np.array_equal(np.array(values)/[1,100,1,1,1,100,100,100,100,100,100,1],v['exits'][h])
        i,j=p.first+a['day'],a['j']
        start=p.market[i,a['buy'],0]
        open_at=lambda w:p.market[i+w['sell']//54,w['sell']%54,0]
        base=open_at(a)
        last=base.copy()
        last[inside]=p.market[i[inside],a['sell'][inside],3]
        other=open_at(c)
        good=np.isfinite(start+base+last+other)
        cash=lambda end:(a['net']-c['net']-a['debit']*((end-other)/start))[good].sum()/100
        assert np.allclose(v['against_f'][h],[good.sum(),cash(base),cash(last)],atol=1.e-6,rtol=0)


def verify405(p,sig):
    def exit_order(p,k,i,j,b,t,cfg):
        level=p.close[i,j,b-cfg.delay-9:b-cfg.delay-3]
        return decision(p,k,i,j,b,cfg,min(level),np.median(level))[-1]
    clock=assignment(p,standard)
    entry=prepare(p,sig,dict.fromkeys('ABCTFUW',clock),exit_order)
    old=p.prove_pairs
    def submit(r,k,*args):
        value=protected_fill(r,k,*args,p)
        if hasattr(p,'special_replay'):
            del p.special_replay
        if value is not None and r['passive']:
            p.special_replay=sale
        return value
    p.submitted=submit
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,x in b.items():
            for r in x:
                i,j=p.first+r['day'],r['j']
                t,e,h,a,u,_=decision(p,k,i,j,int(r['buy']),cfg,r['floor'],r['center']) if r['q'] else (-1,0,0,-1,False,0)
                assert (r['trigger'],r['offer'],r['offer_due'],r['passive'],r['intrabar'])==(t,e,h,a>0,u)
                if a>0:
                    assert r['sell']==a
            if k in 'ABCUW':
                paired(p,x,b['T'],b['F'],b[dict(A='U',B='W').get(k,k)],cfg,v[k])
    p.prove_pairs=prove
    return entry
