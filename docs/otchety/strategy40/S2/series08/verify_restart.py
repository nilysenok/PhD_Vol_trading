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
        items['shifted'][h]+=int(54*int(a['day'])+a['buy']!=54*int(b['day'])+b['buy'])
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
