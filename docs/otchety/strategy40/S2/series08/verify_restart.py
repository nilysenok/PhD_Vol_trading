"""Independent reservation, activation and simultaneous-use check."""
import numpy as np
from audit import integer,amount
from series07.verify_sales import compare
from series07.verify_late import pressure
from series03.verify_orders import up
from series04.verify import reserve
from .verify_fixed import delayed
from .verify_horizon import earliest_net


def compare350(p,x,y,v,cfg):
    items={k:[0,0] for k in ('common','matched','equal','quote','size','plus','minus','shifted')}
    for a,b in zip(x,y):
        assert (a['trigger_day'],a['j'])==(b['trigger_day'],b['j'])
        h=int(a['trigger_day']>=p.split)
        if not (a['q'] and b['q']):
            items['plus'][h]+=int(a['net'])
            items['minus'][h]+=int(b['net'])
            continue
        def purchase(r):
            z=amount(r['o'],int(min(a['q'],b['q'])),cfg.bp)
            return integer(z)+integer(z/2000)
        q=purchase(b)-purchase(a)
        items['common'][h]+=1
        items['shifted'][h]+=int((a['day'],a['buy'])!=(b['day'],b['buy']))
        items['quote'][h]+=q
        items['size'][h]+=int(a['net'])-int(b['net'])-q
        exit_time=54*int(a['day'])+int(a['sell'])
        assert exit_time==54*int(b['day'])+int(b['sell']) and a['x']==b['x']
        end=p.market[p.first+exit_time//54,exit_time%54,0]
        def adjusted(r):
            start=p.market[p.first+r['day'],r['buy'],0]
            return (r['net']-r['debit']*(end-start)/start)/r['debit']
        diff=adjusted(a)-adjusted(b)
        if np.isfinite(diff):
            items['matched'][h]+=1
            items['equal'][h]+=diff*min(a['debit'],b['debit'])
    for k,data in items.items():
        factor=1 if k in ('common','matched','shifted') else 100
        assert np.allclose(v[k],np.array(data)/factor,atol=1.e-6,rtol=0)


def verify350(p,sig):
    entries=delayed(p,sig,{},False)
    assigned=np.where(sig['Tsignal'])
    n=reserve(p,up(p)[2],5)
    reprice={t:pressure(p,t-3,t) for t in range(13,44,3)}
    cases={}
    for k in 'ABCW':
        plus=4 if k in 'AB' else 5
        plan=np.zeros_like(sig['Tsignal'])
        dates=np.full(plan.shape,-1,int)
        accepted=np.zeros_like(plan)
        clock=np.full(plan.shape,2)
        for t,j in zip(*assigned):
            d=t+plus
            i=p.first+d
            plan[d,j]=True
            dates[d,j]=t
            new=next((slot for slot in reprice if reprice[slot][i,j]),None)
            slot=clock[d,j]={'A':51,'B':new or 43,'C':2,'W':2}[k]
            f,e=p.close[i,j,1],p.close[i-1,j,45]
            hit=next((s for s in range(t,t+4) if n[p.first+s,j]),-1)
            reason='order'
            if hit>=0:
                reason='N'
            elif k=='B' and new is None:
                reason='no_hit'
            elif k=='C' and not f<e:
                reason='no_confirm' if np.isfinite(f+e) else 'no_price'
            elif not np.isfinite(p.close[i,j,slot-1]):
                reason='no_guard'
            accepted[d,j]=reason=='order'
            cases[k,d,j]=(t,hit,reason)
        for field,val in [('trigger_day',dates),('signal',plan),('accept',accepted)]:
            assert np.array_equal(sig[k+field],val)
        for field in ('reference','scale','shock'):
            assert np.allclose(sig[k+field],np.roll(sig['T'+field],plus,0),equal_nan=True)
        assert np.all(sig[k+'anchor']==(224 if k in 'AB' else 170))
        assert np.all(sig[k+'target']==np.inf) and np.all(sig[k+'weight']==1)
        entries[k]=clock
    p.withheld=lambda k,cfg:0 if k=='X' else (cfg.reserve+1)//2
    def snapshot(b,cfg):
        p.sold={(r['day'],r['j']):int(r['sell'])%54 for r in b['T'] if r['q']}
    def known(k,d,j):
        t=cases[k,d,j][0]
        edge={'A':50,'B':9,'C':52,'W':52}[k]
        x=p.sold.get((t,j),-1)
        return x if 0<=x<=edge else -1
    def weight(k,d,j,prior):
        return int(k in 'TUX' or known(k,d,j)>=0)
    p.snapshot,p.check_weight=snapshot,weight
    def prove(b,v,cfg):
        compare(p,b['U'],b['T'],v['U'])
        for k,r in b.items():
            free={}
            for row in r:
                d,j=row['day'],row['j']
                t=row['trigger_day']
                assert free.get(j,-1)<t
                free[j]=row['release']
                assert row['release']==t+(4 if k=='X' else 8)
                if k in 'TUX':
                    nd=-1 if k=='X' else next((s for s in range(d,d+4) if n[p.first+s,j]),-1)
                    assert d==t and row['nday']==nd and row['source_sell']==-1
                else:
                    assert (t,row['nday'],row['reason'])==cases[k,d,j]
                    assert row['source_sell']==known(k,d,j)
                    if row['q']:
                        assert 0<=row['source_sell']<int(d-t-4)*54+row['buy']-cfg.delay
                        assert d+row['sell']//54==t+8
                if row['status']=='filter':
                    assert not any(row[f] for f in ('q','guard','posted','limit','debit'))
            if k in 'TUX':
                continue
            if k!='W':
                compare350(p,r,b['W'],v[k],cfg)
            assert v[k]['denied']==sum(r['effective']==0)
            a=set()
            incurs=0.
            count=0
            for z in (b['T'],r):
                for trade in z[z['q']>0]:
                    num=int(trade['sell'])//54
                    for day in range(num+1):
                        d,j=int(trade['day'])+day,trade['j']
                        frac=trade['bars'] if day==0 else trade['future_bars'][day-1]
                        incurs+=trade['debit']*frac/p.nbars[p.first+d,j]
                        count+=1
                        a.add((d,j))
            assert (len(a),count-len(a))==(v[k]['combined_days'],v[k]['same_day'])
            assert abs(incurs*100/cfg.reserve/17/len(p.days)-v[k]['combined_exp'])<1.e-8
            for name,other in [('combined',[]),('frequent',[b['X']])]:
                early=total=0
                for m,sign in [(r,1),(b['T'],1)]+[(s,-1) for s in other]:
                    early+=sign*earliest_net(m,p.split)
                    total+=sign*sum(m['net'])
                assert v[k][name]==[early/100,(total-early)/100]
    p.prove_pairs=prove
    return entries


def verify351(p,sig):
    from fractions import Fraction
    from series07.verify_final import protected_fill
    entries=delayed(p,sig,{},False)
    n=reserve(p,up(p)[2],5)
    new={slot:pressure(p,slot-3,slot) for slot in (22,25,28,31)}
    ref=sig['Tsignal']
    cases={}
    for k in 'ABC':
        delay=6 if k=='C' else 5
        after=np.roll(ref,delay,0)
        assert not (ref&after).any()
        clocks=entries['T'].copy()
        triggers=sig['Ttrigger_day'].copy()
        for d,j in zip(*np.where(ref)):
            i=p.first+d+delay
            new_hit=next((z for z in new if new[z][i,j]),None)
            clocks[d+delay,j]=(new_hit or 31) if k=='B' else 2
            triggers[d+delay,j]=d
            cases[k,d+delay,j]=(d,new_hit)
        entries[k]=clocks
        for f,v in [('signal',after|ref),('accept',ref|after),('trigger_day',triggers),
                    ('anchor',np.where(after,116 if k=='C' else 170,224))]:
            assert np.array_equal(sig[k+f],v)
        for f in ('reference','shock','scale'):
            values=sig['T'+f].copy()
            values[after]=values[ref]
            assert np.allclose(sig[k+f],values,equal_nan=True)
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'target']==np.inf)
    def expected(k,i,j,o,q,cost,cfg,limit):
        return 224 if k=='U' and any(n[i:i+4,j]) else limit
    def snapshot(b,cfg):
        p.prior={(k,a['day'],a['j']):a for k in 'ABC' for a in b[k] if ref[a['day'],a['j']]}
    def reason(k,d,j):
        if (k,d,j) not in cases:
            return 'order'
        t,hit=cases[k,d,j]
        prior=p.prior[k,t,j]
        if prior['q']==0:
            return 'no_first'
        assert (int(t)+int(prior['sell'])//54)<d
        if n[p.first+t:p.first+t+4,j].any():
            return 'N'
        if k=='B' and hit is None:
            return 'no_hit'
        z=p.close[p.first+d,j,entries[k][d,j]-1]
        if not np.isfinite(z):
            return 'no_guard'
        return 'no_confirm' if k=='C' and not z<prior['x'] else 'order'
    def submitted(row,k,i,j,h,money,lot,cfg):
        if k!='C' or (k,i-p.first,j) not in cases:
            return protected_fill(row,k,i,j,h,money,lot,cfg,p)
        prior=p.prior[k,i-p.first-6,j]
        limit=Fraction(str(prior['x']))
        guard=min(limit,Fraction(str(p.close[i,j,1]))*201/200)
        q=lot*(money//(guard*Fraction(10000+cfg.bp,10000)*lot))
        assert (row['posted'],row['guard'])==(q,float(guard))
        o=p.open[i,j,h]
        if not q:
            assert row['status']=='sub_lot'
        elif not np.isfinite(o):
            assert row['status']=='no_open'
        elif Fraction(str(o))>=limit or Fraction(str(o))>guard:
            assert row['status']=='guard'
        else:
            assert row['route']=='market'
            return o,q
        return None
    p.snapshot,p.expected,p.submitted=snapshot,expected,submitted
    p.check_weight=lambda k,d,j,prior:int(reason(k,d,j)=='order')
    def prove(b,v,cfg):
        compare(p,b['U'],b['T'],v['U'])
        for k,r in b.items():
            kept=set()
            for a in r:
                d,j=a['day'],a['j']
                second=(k,d,j) in cases
                t=cases[k,d,j][0] if second else d
                nd=-1 if k=='X' else next((z for z in range(t,t+4) if n[p.first+z,j]),-1)
                key=t,j,1+int(second)
                assert key==(a['trigger_day'],a['j'],a['phase']) and key not in kept
                kept.add(key)
                assert (a['nday'],a['release'])==(nd,t+(4 if k=='X' else 8))
                sell=-1
                if second and p.prior[k,t,j]['q']:
                    sell=p.prior[k,t,j]['sell']%54
                assert (a['reason'],a['source_sell'])==(reason(k,d,j),sell)
                if a['status']=='filter':
                    assert not any(a[h] for h in ('posted','guard','limit'))
            if k in 'ABC':
                prove351(p,r,b['T'],b['U'],b['X'],cfg,v[k])
    p.prove_pairs=prove
    return entries


def prove351(p,r,t,u,x,cfg,v):
    fields='unchanged changed absent repeat complete skip year boundary first later gross fee slip size missed new'.split()
    values={k:[0,0] for k in fields}
    residual=[0.,0.]
    def indexed(z):
        if not z['q']:
            return 0.
        i=p.first+int(z['day'])
        a=p.market[i,z['buy'],0]
        b=p.market[i+z['sell']//54,z['sell']%54,0]
        return z['net']-(b-a)/a*z['debit']
    by_id={(a['trigger_day'],a['j'],a['phase']):a for a in r}
    assert len(by_id)==2*len(t)==len(r)
    for c,d in zip(t,u):
        day,j=c['day'],c['j']
        a=by_id[day,j,1]
        b=by_id[day,j,2]
        h=int(day>=p.split)
        shared=bool(a['q'] and c['q'])
        if shared:
            assert (a['x'],a['sell'],a['o'],a['buy'])==(c['x'],c['sell'],c['o'],c['buy'])
            values['unchanged' if a['q']==c['q'] else 'changed'][h]+=1
            q=min(a['debit'],d['debit'])
            gain=(indexed(a)+indexed(b))*q/a['debit']-indexed(d)*q/d['debit']
            if np.isfinite(gain):
                residual[h]+=gain/100
                values['complete'][h]+=int(b['q']>0)
        values['first'][h]+=int(a['net']-c['net'])
        values['later'][h]+=int(b['net'])
        values['absent'][h]+=int(a['q']==0)
        if b['q']:
            values['year'][h]+=int(p.days[day].year!=p.days[b['day']].year)
            values['boundary'][h]+=int(day<p.split<=b['day'])
        if shared and b['q']:
            assert (int(b['day'])+b['sell']//54,b['sell']%54,b['x'])==(day+8,d['sell']%54,d['x'])
            q=int(min(a['q'],b['q'],c['q']))
            cash=amount(a['x'],q,-cfg.bp)
            purchase=amount(b['o'],q,cfg.bp)
            before=integer(amount(a['x'],q,0))-integer(amount(b['o'],q,0))
            fee=integer(cash/2000)+integer(purchase/2000)
            paid=integer(cash)-integer(purchase)
            values['repeat'][h]+=1
            values['gross'][h]+=before
            values['fee'][h]+=fee
            values['slip'][h]+=before-paid
            values['size'][h]+=int(c['net']+b['net']-d['net'])-paid+fee
        else:
            values['skip'][h]+=int(c['sell']!=d['sell'])
            values['missed'][h]+=int(d['net']-c['net'])
            values['new'][h]+=int(b['net'])
    assert np.allclose(residual,v['adjusted'],atol=1.e-6,rtol=0)
    for i,k in enumerate(fields):
        assert np.array_equal(v[k],np.array(values[k])/(1 if i<8 else 100))
    for label,ref in [('short',t),('frequent',x)]:
        early=earliest_net(r,p.split)-earliest_net(ref,p.split)
        assert v[label]==[early/100,(sum(r['net'])-sum(ref['net'])-early)/100]


def verify352(p,sig):
    from .verify_fixed import cash330,equivalent,exposure
    entries=delayed(p,sig,dict.fromkeys('LABCW',8),False,False)
    old=p.prove_pairs
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k=='A':
            return 62
        if k not in 'BC':
            return limit
        start=sig[k+'reference'][i-p.first,j]
        for morning in range(i+1,i+4):
            f=p.close[morning,j,1]
            if k=='B' and start<=f:
                return 54*(morning-i)+2
            if k=='C':
                past=p.close[i:morning,j,:].reshape(-1)[8+cfg.delay:]
                g=p.close[morning,j,0]
                seen=past[np.isfinite(past)]
                if len(seen) and f<=g and np.all(f<=seen):
                    return 54*(morning-i)+2
        return limit
    p.expected=expected
    def prove(b,v,cfg):
        old(b,v,cfg)
        y=b['L']
        for k in 'ABC':
            x=b[k]
            compare(p,x,y,v[k])
            cash330(p,x,y,v[k])
            equivalent(exposure(p,x),exposure(p,b['W']),v[k]['ordinary'])
            saved=np.zeros(2)
            for record,sign in [(x,-1),(y,1)]:
                for r in record[record['q']>0]:
                    d=int(r['day'])
                    for lag in range(1,1+int(r['sell'])//54):
                        saved[int(d>=p.split)]+=sign*r['debit']*p.rf[d+lag]/100
            assert np.allclose(v[k]['savings'],saved,atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entries


def verify353(p,sig):
    from fractions import Fraction
    from statistics import median
    from series07.verify_wait import confirm
    from series07.verify_prior import cash330
    entries=delayed(p,sig,dict.fromkeys('ABCL',8),False)
    base=p.submitted
    old=p.prove_pairs
    def past(i,j,t,cfg,shares=False):
        hist=[]
        for d in range(i-1,i-41,-1):
            if np.isfinite(p.close[d,j,53]+p.close[d,j,t]):
                z=p.volume[d,j,t]
                hist.append(z if shares else z*(p.high if cfg.upper else p.low)[d,j,t])
            if len(hist)==20:
                return Fraction(str(median(hist)))
        return 0
    def cap(k,i,j,cfg,v):
        if k=='A':
            return min(v,past(i-4,j,int(entries['T'][i-4-p.first,j])+cfg.delay,cfg))
        if k=='C':
            required=Fraction(20*(cfg.reserve-2),2001)
            if min(v,past(i,j,8,cfg))*cfg.participation/100<required:
                return 0
        return v
    def submitted(r,k,i,j,t,money,lot,cfg):
        if k!='B':
            return base(r,k,i,j,t,money,lot,cfg)
        shares=past(i,j,8,cfg,True)
        limit=lot*(shares*cfg.participation//(100*lot))
        guard=Fraction(str(p.close[i,j,7]))*201/200
        assert r['exit_cap']==limit
        if limit==0:
            assert r['guard']==float(guard) and not r['posted'] and r['status']=='sub_lot'
            return None
        return base(r,k,i,j,t,min(money,guard*limit*Fraction(10000+cfg.bp,10000)),lot,cfg)
    p.verify_ceiling,p.submitted=cap,submitted
    def prove(b,v,cfg):
        old(b,v,cfg)
        y=b['L']
        for k in 'ABC':
            x=b[k]
            cash330(p,x,y,v[k])
            confirm(p,x,y,v[k],cfg)
            assert v[k]['saved']==sum(y['debit']-x['debit'])/100
            n=[0,0]
            for a,c in zip(x,y):
                assert a['q']<=c['q']
                n[int(a['day']>=p.split)]+=int(a['q']!=c['q'])
                if k!='B' or a['status'] in ('no_budget','filter'):
                    assert not a['exit_cap']
            assert n==v[k]['changes']
    p.prove_pairs=prove
    return entries
