"""Rational reconstruction of the half-price observation and both sale legs."""
from datetime import datetime,time,timedelta
from fractions import Fraction
from math import isfinite,log
import json
import numpy as np
from audit import integer,amount
from k12dev import NAMES,GRID
from .verify_metal import observation as independent


def observation(p,i,j,lag):
    if not hasattr(p,'cached_observations'):
        p.cached_observations={}
    key=int(i),int(j),lag
    if key not in p.cached_observations:
        p.cached_observations[key]=independent(p,*key)
    return p.cached_observations[key]
from .screen import CLOCK,Opportunity
from .support import estimate


def close_enough(p,i,j,opening):
    ref=p.raw[2][0][i,j]
    if opening<ref:
        for period in (1,2):
            c=p.close[i+period,j,45]
            if isfinite(c) and 2*Fraction(str(c))>=Fraction(str(opening))+Fraction(str(ref)):
                return period
    return 0


def trigger(p,key,i,j,opening,h):
    if key in 'VW':
        return key=='W',0,0
    lag=int(key in 'LMN')
    def item(u):
        a,b,_=observation(p,u,j,lag)
        stamp=p.dates[lag][u]
        if not a[-1]:
            return 0,0.,0.
        return (stamp['source'],a[1] if key in 'PQR' else stamp['m'],a[1]*a[5] if key=='P' else b[-1])
    prior=value=score=0
    if key!='T':
        prior,value,score=item(i+h)
    if prior and key in 'ALP':
        return round(float(score),10)<=0,prior,0
    c=p.close[i+h+1,j,1]
    short=isfinite(c) and 2*Fraction(str(c))<Fraction(str(opening))+Fraction(str(p.raw[2][0][i,j]))
    if key in 'TALP':
        return short,prior,0
    update,new,_=item(i+h+1)
    if update and prior:
        if key in 'BMQ' and round(float(new-value),10)<0:
            short=True
        if key in 'CNR' and round(float(value),10)>=0>round(float(new),10):
            short=False
    return short,prior,update


def replay(row,funds,p,cfg,key,i,j,k,opening,q,lot):
    first=close_enough(p,i,j,opening)
    assert row['hit_day']==first
    target=0 if key=='X' else q if key=='U' else (q//lot//2)*lot
    due=54*first+46+cfg.delay if first and target else 0
    def available(stamp):
        h,t=divmod(stamp,54)
        return next((54*h+s for s in range(t,53) if np.isfinite(p.open[i+h,j,s])),0)
    sold=available(due) if due else 0
    assert row['trim_due']==due and row['trim_miss']==bool(due and not sold)
    partial=sold and target<q
    short,old,new=trigger(p,key,i,j,opening,first) if partial else (False,0,0)
    assert (row['fact'],row['next_fact'])==(old,new)
    final_due=due if sold and not partial else 54*(first+1)+8 if short else 224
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


def delay_proof(folder):
    from audit import amount,integer
    def debit(row,q):
        paid=amount(row['o'],q,2)
        return integer(paid)+integer(paid/2000)
    lag=json.loads((folder/'comparison.json').read_text())['lag']
    with np.load(folder/'base.npz') as first,np.load(folder/'late.npz') as later:
        for k,r in lag.items():
            n={key:0 for key in r}
            for a,b in zip(first[k],later[k]):
                assert (a['day'],a['j'],a['buy']+1)==(b['day'],b['j'],b['buy'])
                n['base_guard']+=int(a['status']=='guard')
                n['late_guard']+=int(b['status']=='guard')
                delta=int(b['net'])-int(a['net'])
                n['delta']+=delta
                q=min(int(a['q']),int(b['q']))
                if q:
                    n['both']+=1
                    n['changed']+=int(a['o']!=b['o'])
                    change=debit(a,q)-debit(b,q)
                    def credit(row):
                        count=(q//int(row['lot'])//2)*int(row['lot']) if row['trim_q'] else 0
                        total=0
                        for number,quote in ((q-count,row['x']),(count,row['trim_price'])):
                            if number:
                                v=amount(quote,number,-2)
                                total+=integer(v)-integer(v/2000)
                        return total
                    n['buy_effect']+=change
                    exit_change=credit(b)-credit(a)
                    n['sell_effect']+=exit_change
                    change+=exit_change
                    n['price']+=change
                    n['size']+=delta-change
                elif a['q']:
                    n['lost']+=1
                    n['missed']-=delta
                elif b['q']:
                    n['new']+=1
                    n['added']+=delta
            for key,v in n.items():
                assert v/(100 if key in ('price','size','added','missed','delta','buy_effect','sell_effect') else 1)==r[key]
