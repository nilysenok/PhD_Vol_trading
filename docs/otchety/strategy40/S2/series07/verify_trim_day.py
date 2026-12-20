"""Audit balances using marked equity including accumulated sale proceeds."""
import numpy as np
from audit import integer,amount


def replay(row,funds,p,cfg,key,i,j,k,opening,q,lot):
    from fractions import Fraction
    first=0
    if key=='A':
        dates=np.flatnonzero(p.close[i+1:i+4,j,45]>opening)
        if dates.size:
            first=int(dates[0])+1
    elif key=='B':
        ratio=[]
        for t in range(i,i+4):
            e=p.close[t,j,45]
            u=p.market[t,45,3]
            ratio.append(Fraction(str(e))/Fraction(str(u)) if np.isfinite(e+u) else None)
            if len(ratio)>=3 and None not in ratio[-3:]:
                v,w,z=ratio[-3:]
                if z/w<w/v<1:
                    first=t-i
                    break
    elif key in 'CU':
        first=2 if key=='C' else 1
    target=(q//lot//2)*lot if key in 'ABC' else q
    due=54*first+46+cfg.delay if first and target else 0
    def available(stamp):
        h,t=divmod(stamp,54)
        return next((54*h+s for s in range(t,53) if np.isfinite(p.open[i+h,j,s])),0)
    sold=available(due) if due else 0
    assert row['trim_due']==due and row['trim_miss']==bool(due and not sold)
    partial=sold and target<q
    final_due=due if sold and not partial else 224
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
