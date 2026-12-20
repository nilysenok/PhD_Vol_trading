"""One buy, optional partial exit, then one liquidation. Prices in rubles, cash in kopecks."""
from decimal import Decimal
import numpy as np
from book import price,cents,charge

FIELDS=[('trim_q','i8'),('trim_due','i2'),('trim_sell','i2'),('trim_price','f8'),
        ('trim_credit','i8'),('trim_fee','i8'),('fee_buy','i8'),('fee_final','i8'),
        ('trim_bars','i2'),('trim_miss','?')]


from series07.orders import install,source
from .metal import fields


def hit(p,i,j,opening):
    anchor=p.goal[i,j]
    if opening>=anchor:
        return 0
    target=Decimal(str(anchor))+Decimal(str(opening))
    for h in (1,2):
        a=p.close[i+h,j,45]
        if np.isfinite(a) and Decimal(str(a))*2>=target:
            return h
    return 0


def observe(p,i,j,lag):
    a,z,label=fields(p,i,j,lag)
    return (p.metal[lag][0][i] if a[-1] else 0,
            p.metal[lag][5][i].mean() if a[-1] else 0.,z[-1],a[1],a[1]*a[5])


def choose(p,key,i,j,opening,h,row):
    if key in 'VW':
        return key=='W'
    lag=int(key in 'LMN')
    def record(d):
        return observe(p,i+h+d,j,lag)
    def rounded(v):
        return round(float(v),10)
    if key in 'ALP':
        fact,m,g,f,e=record(0)
        row['fact']=fact
        if fact:
            return rounded(e if key=='P' else g)<=0
    observed=p.close[i+h+1,j,1]
    repeat=bool(np.isfinite(observed) and
                2*Decimal(str(observed))<Decimal(str(opening))+Decimal(str(p.goal[i,j])))
    if key in 'TALP':
        return repeat
    old,m0,_,f0,_=record(0)
    new,m1,_,f1,_=record(1)
    row['fact'],row['next_fact']=old,new
    if not old or not new:
        return repeat
    assert old<new
    left,right=(f0,f1) if key in 'QR' else (m0,m1)
    if key in 'BMQ':
        return repeat or rounded(right-left)<0
    assert key in 'CNR'
    return repeat and not (rounded(left)>=0 and rounded(right)<0)


def fill(p,key,row,cfg,i,j,k,opening,q,lot,debit,buy_fee):
    h=row['hit_day']=hit(p,i,j,opening)
    part=q if key=='U' else 0 if key=='X' else q//(2*lot)*lot
    due=224
    if h and part:
        row['trim_due']=54*h+46+cfg.delay
        available=np.flatnonzero(p.present[i+h,j,46+cfg.delay:53])
        if not len(available):
            row['trim_miss']=True
        elif key=='U':
            due=int(row['trim_due'])
        else:
            t=46+cfg.delay+int(available[0])
            row['trim_q'],row['trim_sell']=part,h*54+t
            row['trim_price']=p.open[i+h,j,t]
            row['trim_credit'],row['trim_fee']=charge(part,price(row['trim_price'],-cfg.bp))
            row['trim_bars']=p.present[i+h,j,:t].sum()
            row['over_out']=part*100>p.volume[i+h,j,t]*cfg.participation
            if choose(p,key,i,j,opening,h,row):
                due=(h+1)*54+8
    end,slot=divmod(due,54)
    t=slot+int(np.flatnonzero(p.present[i+end,j,slot:53])[0])
    x=p.open[i+end,j,t]
    n=int(row['trim_q'])
    credit,fee=charge(q-n,price(x,-cfg.bp))
    row['q'],row['side'],row['status'],row['route']=q,1,'carry','market'
    row['o'],row['x'],row['sell'],row['due']=opening,x,end*54+t,due
    row['fee_buy'],row['fee_final']=buy_fee,fee
    row['credit'],row['debit']=credit+row['trim_credit'],debit
    row['fee']=buy_fee+row['trim_fee']+fee
    row['net']=row['credit']-debit-row['fee']
    row['gross']=cents(Decimal(str(x))*(q-n)+Decimal(str(row['trim_price']))*n-Decimal(str(opening))*q)
    row['over_in']=q*100>p.volume[i,j,k]*cfg.participation
    row['over_out']|=(q-n)*100>p.volume[i+end,j,t]*cfg.participation
    row['bars']=p.present[i,j,k:].sum()
    prior=None
    for night in range(end):
        last=p.close[i+night,j,p.present[i+night,j]][-1]
        row['marks'][night]=last
        held=q-n if n and night>=h else q
        mark=cents(Decimal(str(last))*held)
        if night:
            row['future_bars'][night-1]=p.nbars[i+night,j]
            flow=int(row['trim_credit']-row['trim_fee']) if n and night==h else 0
            row['future_net'][night-1]=mark-prior+flow
        else:
            row['mark']=last
            start=mark-debit-buy_fee
        prior=mark
    row['future_net'][end-1]=credit-fee-prior
    row['future_bars'][end-1]=p.present[i+end,j,:t].sum()
    row['next_net']=row['future_net'].sum()
    row['next_bars']=row['future_bars'][0]
    assert start+row['next_net']==row['net']


def setup(p,keys):
    src,h=source(p)
    p.goal=src.reference
    result=install(p,src,dict.fromkeys(keys,h))
    p.special_fill=fill
    p.extra_fields.extend([*FIELDS,('hit_day','i2'),('fact','i4'),('next_fact','i4'),
                           ('screen_value','f8'),('screen_sale','i2')])
    return result
