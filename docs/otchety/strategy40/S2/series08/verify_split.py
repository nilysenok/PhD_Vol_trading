"""Audit balances using marked equity including accumulated sale proceeds."""
import numpy as np
from audit import integer,amount


def replay(row,funds,p,cfg,key,i,j,k,opening,q,lot):
    from fractions import Fraction
    when,target,standard=p.check_trim(key,i,j,opening,q,lot,cfg)
    due=when if target else 0
    assert target==row['trim_target']
    def available(stamp):
        h,t=divmod(stamp,54)
        return next((54*h+s for s in range(t,53) if np.isfinite(p.open[i+h,j,s])),0)
    sold=available(due) if due else 0
    assert row['trim_due']==due and row['trim_miss']==bool(due and not sold)
    partial=sold and target<q
    final_due=due if sold and not partial else standard
    last=available(final_due)
    assert row['due']==final_due and row['sell']==last and last>k and row['status']=='carry'
    h,t=divmod(last,54)
    a=amount(opening,q,cfg.bp)
    netcost=integer(a)+integer(a/2000)
    assert row['debit']==integer(a) and row['fee_buy']==integer(a/2000) and netcost<=funds
    legs=[(target,sold),(q-target,last)] if partial else [(q,last)]
    prices=p.market[i,k,0]
    risk=0.
    flow=np.zeros(h+1,np.int64)
    shares=np.zeros(h+1,np.int64)
    bars=np.zeros(h+1,np.int64)
    units=np.zeros(h+1,np.int64)
    fees=credit=0
    gross=-amount(opening,q,0)
    over=False
    if not partial:
        assert all(not row[name] for name in ('trim_q','trim_price','trim_bars','trim_sell','trim_fee','trim_credit'))
    for size,stamp in legs:
        day,slot=divmod(stamp,54)
        x=p.open[i+day,j,slot]
        b=amount(x,size,-cfg.bp)
        gross+=amount(x,size,0)
        fee=integer(b/2000)
        payment=integer(b)
        if stamp!=last:
            assert 0<size<q and stamp<last and stamp>=due
            assert row['trim_sell']==stamp and row['trim_q']==size and row['trim_price']==x
            assert row['trim_credit']==payment and row['trim_fee']==fee
            assert row['trim_bars']==np.isfinite(p.close[i+day,j,:slot]).sum()
        else:
            assert row['x']==x and row['fee_final']==fee
        risk+=integer(a)*(size/q)*(p.market[i+day,slot,0]/prices-1)
        over|=size*100>p.volume[i+day,j,slot]*cfg.participation
        flow[day]+=payment-fee
        shares[:day]+=size
        credit+=payment
        fees+=fee
        for d in range(day+1):
            v=p.close[i+d,j,k if d==0 else 0:slot if d==day else 54]
            duration=np.isfinite(v).sum()
            bars[d]=max(bars[d],duration)
            units[d]+=duration*size
    assert row['fee']==fees+integer(a/2000) and row['credit']==credit
    assert row['gross']==(1 if gross>=0 else -1)*integer(abs(gross))
    assert row['over_out']==over and row['over_in']==(q*100>p.volume[i,j,k]*cfg.participation)
    equity=flow.cumsum()
    for d in range(h):
        close=p.close[i+d,j]
        mark=close[np.isfinite(close)][-1]
        assert mark==row['marks'][d]
        equity[d]+=integer(amount(mark,int(shares[d]),0))
    assert row['mark']==row['marks'][0] and not row['marks'][h:].any()
    cash=np.diff([netcost]+equity.tolist())
    assert np.array_equal(cash[1:],row['future_net'][:h]) and not row['future_net'][h:].any()
    assert row['net']==cash.sum() and row['next_net']==cash[1:].sum()
    assert row['bars']==bars[0] and np.array_equal(row['future_bars'][:h],bars[1:])
    assert row['next_bars']==bars[1] and not row['future_bars'][h:].any()
    count=np.isfinite(p.close[i:i+h+1,j]).sum(1)
    return cash,(units/q)/count*integer(a)/cfg.reserve,cash.sum()-risk


def verify(p,sig,choose,fixed):
    from .verify_conditional import schedule
    from .verify_horizon import earliest_net
    from series03.verify_orders import up
    from series04.verify import reserve
    entries=schedule(p,sig)
    n=reserve(p,up(p)[2],5)
    def check(k,i,j,o,q,lot,cfg):
        if k=='X' or (fixed and k=='T') or any(n[t,j] for t in range(i,i+4)):
            return 0,0,224
        if k=='U':
            return 0,0,440
        when,target=choose(k,i,j,o,q,lot,cfg)
        return when,target,440
    p.special_replay,p.check_trim=replay,check
    def prove(b,v,cfg):
        from fractions import Fraction
        for k,r in b.items():
            val=v[k]
            fees=np.zeros(3,np.int64)
            counts=np.zeros(2,int)
            net=np.zeros((2,2),np.int64)
            adj=np.zeros(2)
            rounded=[]
            for h,x in enumerate(r):
                day,j=int(x['day']),x['j']
                part=int(day>=p.split)
                i=p.first+day
                assert x['release']==day+(4 if k=='X' else 8)
                when=next((m for m in range(4) if n[i+m,j]),None) if x['q'] and k!='X' else None
                assert x['nday']==(-1 if when is None else day+when)
                if k in 'ABC':
                    a,u=b['T'][h],b['U'][h]
                    for f in ('day','j','q','buy','debit','guard','posted','o','fee_buy'):
                        assert x[f]==a[f]==u[f]
                if not x['q']:
                    assert all(not x[f] for f in x.dtype.names if f.startswith('trim_') or f.startswith('fee_'))
                    continue
                fees+=[x['fee_buy'],x['trim_fee'],x['fee_final']]
                counts[part]+=int(x['trim_q']>0)
                units=int(x['q'])
                adj[part]+=int(x['net'])/100
                for d in range(1,1+int(x['sell'])//54):
                    qty=units if d<=int(x['trim_sell'])//54 else units-int(x['trim_q'])
                    adj[part]-=x['debit']*p.rf[day+d]*qty/units/100
                if k in 'ABC':
                    net[:,part]+=[x['net']-a['net'],x['net']-u['net']]
                    if fixed:
                        m=units if x['sell']==a['sell'] else int(x['trim_q'])
                        rounded.append(Fraction(int(x['net'])*units-m*int(a['net'])-(units-m)*int(u['net']),units))
            assert np.allclose(val['adjusted'],adj,atol=1.e-6,rtol=0)
            assert np.array_equal(val['reduced'],counts) and np.array_equal(val['fees'],fees/100)
            assert val['ready']==sum(r['trim_due']>0) and val['miss']==sum(r['trim_miss'])
            if k in 'ABC':
                assert np.array_equal(val['profit'],net/100)
                early=earliest_net(r,p.split)-earliest_net(b['X'],p.split)
                assert [early/100,(sum(r['net'])-sum(b['X']['net'])-early)/100]==val['frequent']
                if fixed:
                    assert abs(float(sum(rounded)/100)-val['rounding'])<1.e-8
                    assert abs(float(max(map(abs,rounded))/100)-val['rounding_max'])<1.e-8
    p.prove_pairs=prove
    return entries


def verify362(p,sig):
    def choose(k,i,j,o,q,lot,cfg):
        from statistics import median
        if k=='B':
            v=[p.volume[t,j,8] for t in range(i-36,i+4)
               if np.isfinite(p.volume[t,j,8]+p.close[t,j,-1])]
            capacity=int(median(v[-20:])*cfg.participation/100) if len(v)>=20 else 0
            return 224,max(0,q-(capacity//lot)*lot)
        if k=='C' and not any(p.close[t,j,45]>=sig[k+'reference'][i-p.first,j] for t in range(i+1,i+4)):
            return 0,0
        return 224,(q//(lot*2))*lot
    return verify(p,sig,choose,True)


def verify363(p,sig):
    def days(t,j):
        if not np.isfinite(p.close[t,j,45]):
            return np.nan
        x=p.low[t,j,:46]*p.volume[t,j,:46]
        return x[np.isfinite(x)].sum()
    def choose(k,i,j,o,q,lot,cfg):
        part=(q//lot//2)*lot
        if k=='T':
            return 224,part
        for t in range(i+4,i+8):
            if k=='C':
                e=p.close[t,j,45]
                if not (o<e and e>=sig[k+'reference'][i-p.first,j]):
                    continue
                prev=[days(v,j) for v in range(t-40,t)]
                prior=[v for v in prev if np.isfinite(v)][-20:]
                if len(prior)==20 and days(t,j)>np.median(prior):
                    return 54*(t-i)+46+cfg.delay,part
            elif t>i+4:
                def close(h):
                    x=p.close[t-1,h]
                    ok=x[np.isfinite(x)]
                    return ok[-1] if ok.size else np.nan
                if k=='A' and close(j)>p.open[t,j,0]:
                    return 54*(t-i)+2+cfg.delay,part
                if k=='B' and close(j)>p.close[t,j,0]:
                    other=[close(h)-p.close[t,h,0] for h in range(17) if h!=j]
                    if np.isfinite(other).all() and sum(v>0 for v in other)>=9:
                        return 54*(t-i)+2+cfg.delay,part
        return 0,0
    entries=verify(p,sig,choose,False)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            result=np.zeros((2,4),np.int64)
            for x,t in zip(b[k],b['T']):
                if not x['trim_q']:
                    continue
                d,j=int(x['day']),x['j']
                i=p.first+d+int(x['trim_sell'])//54
                quote={'A':p.open[i,j,0],'B':p.close[i,j,0],'C':p.close[i,j,45]}[k]
                gross=integer(amount(quote,int(x['q']),0))
                net=gross-int(x['debit'])-int(x['fee_buy'])
                result[int(d>=p.split)]+=[net,int(x['net'])-net,int(x['net'])-t['net'],t['net']]
            assert np.array_equal(v[k]['event'],result/100)
    p.prove_pairs=prove
    return entries
