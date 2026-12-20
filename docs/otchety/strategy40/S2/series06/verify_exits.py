"""Reconstruct the scheduled time before reading the price at that time."""
import numpy as np
from .verify_day import clock_rows,ordinary


def same(p,sig,keys='ABCD'):
    def rows():
        for h,z,sc,masks in clock_rows(p):
            yield h,z,sc['A'],[masks[0]]*len(keys)
    entry=ordinary(p,sig,rows(),keys=keys)
    prior=p.proof
    recovered={}
    def proof(key,book,report):
        prior(key,book,report)
        used=book[book['q']>0]
        short=used[used['sell']<54]
        for label in ('mark','marks','next_net','future_net','next_bars','future_bars'):
            assert not short[label].any()
        assert np.all(short['early_due']>short['buy']) and np.all(short['early_due']<=short['sell'])
        assert not book['early_due'][book['q']==0].any()
        assert report['issued']==sum(book['early_due']!=0) and report['fail']==sum(book['early_miss'])
        assert report['later']==sum(used['due']<used['sell'])
        sums=[0]*5
        for r in used:
            n=int(r['sell'])//54
            sums[0]+=int(r['net'])-sum(r['future_net'][:n])
            for i in range(n):
                sums[i+1]+=int(r['future_net'][i])
        assert report['flows']==[x/100 for x in sums]
        recovered[key]=used,report
        if len(recovered)==len(keys):
            ref=recovered['D'][0]
            for data,out in recovered.values():
                count=[0,0]
                net=[0,0]
                assert len(data)==len(ref)
                for x,y in zip(data,ref):
                    assert all(x[h]==y[h] for h in ('day','j','buy','q','debit','o'))
                    ix=int(x['day']>=p.split)
                    count[ix]+=int(x['sell']!=y['sell'])
                    if not (x['over_in'] or y['over_in'] or x['over_out'] or y['over_out']):
                        net[ix]+=int(x['net']-y['net'])
                assert count==out['changes'] and out['no_pressure']==[v/100 for v in net]
            recovered.clear()
    p.proof=proof
    return entry


def verify282(p,sig):
    entry=same(p,sig)
    def attempted(k,i,j,o,q,cfg):
        if k not in ('A','B'):
            return False
        planned=int(entry[k][i-p.first,j])
        buy=planned+cfg.delay
        due=buy+6 if k=='A' else 51+cfg.delay
        assert buy<due<=52
        p.quick=due-cfg.delay
        return True
    def expected(k,i,j,o,q,paid,cfg,limit):
        if k=='C' and p.present[i+1,j,1]:
            return 54+2
        return 224
    p.attempted,p.expected=attempted,expected
    return entry


def verify283(p,sig):
    from statistics import median
    entry=same(p,sig)
    def expected(k,i,j,o,q,paid,cfg,limit):
        h=int(entry[k][i-p.first,j])-3
        if k=='A':
            return 54+h
        if k=='C':
            def first(u):
                return sum(p.low[u,j,t]*p.volume[u,j,t] for t in range(1,7))
            old=[first(u) for u in range(i-39,i+1) if p.present[u,j,1:7].all()]
            if len(old)>=20 and first(i+1)>=median(old[-20:]):
                return 57+h
        return 57+h if k=='B' else 62
    p.expected=expected
    return entry


def verify284(p,sig):
    entry=same(p,sig)
    def trigger(k,i,j,h):
        start=int(entry[k][i-p.first,j])-3
        mark=p.close[i+h,j,45]
        value=p.open[i,j,start]
        if k=='D':
            return False
        if k=='C':
            peak=max(range(start,start+3),key=lambda u:p.volume[i,j,u])
            return mark>p.close[i,j,peak]
        if k=='A':
            return value<=mark
        def behind(day,t):
            rel=p.close[day,:,t]/p.open[i,:,start]
            return rel[j]-np.mean(np.delete(rel,j))
        return behind(i,start+2)<0<=behind(i+h,45)
    def attempted(k,i,j,o,q,cfg):
        p.quick=46
        return trigger(k,i,j,0)
    def expected(k,i,j,o,q,paid,cfg,limit):
        if trigger(k,i,j,0):
            return limit
        return next((h*54+46 for h in [1,2,3] if trigger(k,i,j,h)),224)
    p.attempted,p.expected=attempted,expected
    return entry


def verify285(p,sig):
    from statistics import median
    entry=same(p,sig,'ABCDT')
    def expected(k,i,j,o,q,paid,cfg,limit):
        if k in 'DT':
            return 224 if k=='D' else 62
        a=int(entry[k][i-p.first,j])-3
        def value(t,start):
            return sum(p.low[t,j,u]*p.volume[t,j,u] for u in range(start,start+3))
        old=[value(t,a) for t in range(i-120,i) if p.present[t,j,a:a+3].all()]
        if len(old)<60:
            return 62
        norm=median(old[-60:])
        current=value(i,a)
        if k=='C':
            prior=p.close[i,j,a-1]
            longer=prior<p.open[i,j,a-3] and prior>p.close[i,j,a+2] and value(i,a-3)>current
            return 224 if longer else 62
        if current>=norm:
            return 62
        if k=='B':
            for u in range(i+1,i+4):
                if value(u,a)>=norm:
                    return 54*(u-i)+a+3+cfg.delay
        return 224
    p.expected=expected
    prior=p.proof
    cache={}
    def proof(key,book,report):
        prior(key,book,report)
        cache[key]=(book,report)
        if len(cache)!=5:
            return
        for rows,v in cache.values():
            count=[0,0]
            net=[0,0]
            cost=[0.,0.]
            for x,y in zip(rows,cache['T'][0]):
                if x['sell']==y['sell']:
                    continue
                d=int(x['day'])
                a=int(d>=p.split)
                count[a]+=1
                net[a]+=int(x['net']-y['net'])
                for h in range(2,1+int(x['sell'])//54):
                    cost[a]+=p.rf[d+h]*int(x['debit'])/100
            assert np.allclose(v['cost_more'],cost,rtol=0,atol=1.e-6)
            assert abs(sum(cost)+cache['T'][1]['interest']-v['interest'])<1.e-6
            assert count==v['longer'] and [x/100 for x in net]==v['short']
            assert np.allclose(v['after'],np.array(net)/100-cost,rtol=0,atol=1.e-6)
        cache.clear()
    p.proof=proof
    return entry


def verify286(p,sig):
    data=dict(sig)
    data['Baccept']=sig['Bsignal']
    def generate():
        for h,z,sc,masks in clock_rows(p):
            yield h,z,sc['A'],[masks[0]]*4
    entry=ordinary(p,data,generate())
    valid=np.array([d.weekday() in (0,5,6) for d in p.days])
    assert np.array_equal(sig['Baccept'],sig['Bsignal']&valid[:,None])
    def trigger(k,i,j,h):
        e=p.close[i+h,j,45]
        if k in ('B','D') or not np.isfinite(e):
            return False
        return (k=='C')==bool(e>=sig[k+'reference'][i-p.first,j])
    def attempted(k,i,j,o,q,cfg):
        p.quick=46
        return p.calendar[i].weekday()==4 and trigger(k,i,j,0)
    def expected(k,i,j,o,q,paid,cfg,limit):
        h=next((v for v in range(4) if p.calendar[i+v].weekday()==4),0)
        return 54*h+46 if h>0 and trigger(k,i,j,h) else 224
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        cal=number=0
        free=[0,0]
        cash=[0.,0.]
        for r in book[book['q']>0]:
            d=r['day']
            h=int(r['sell'])//54
            cal+=(p.days[d+h]-p.days[d]).days
            if h<4 and (p.days[d+h+1]-p.days[d+h]).days>2:
                number+=1
            j=int(d>=p.split)
            cash[j]+=int(r['net'])/100
            for t in range(h):
                cash[j]-=int(r['debit'])*p.rf[d+t+1]/100
            if not (r['over_in'] or r['over_out']):
                free[j]+=int(r['net'])
        assert report['calendar']==cal and report['breaks']==number
        assert report['clear']==[x/100 for x in free]
        assert np.allclose(report['funded'],cash,rtol=0,atol=1.e-6)
    p.proof=proof
    p.attempted,p.expected=attempted,expected
    return entry
