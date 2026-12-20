"""One buy, optional partial exit, then one liquidation. Prices in rubles, cash in kopecks."""
from decimal import Decimal
import numpy as np
from book import price,cents,charge

FIELDS=[('trim_q','i8'),('trim_due','i2'),('trim_sell','i2'),('trim_price','f8'),
        ('trim_credit','i8'),('trim_fee','i8'),('fee_buy','i8'),('fee_final','i8'),
        ('trim_bars','i2'),('trim_miss','?')]


def first(p,key,i,j,o):
    if key=='U':
        return 1
    if key=='C':
        return 2
    if key=='A':
        return next((h for h in range(1,4) if p.close[i+h,j,45]>o),0)
    if key=='B':
        from decimal import localcontext
        for h in (2,3):
            values=p.close[i+h-2:i+h+1,j,45]
            index=p.market[i+h-2:i+h+1,45,3]
            if not np.isfinite(values+index).all():
                continue
            with localcontext() as ctx:
                ctx.prec=120
                a,b,c=(Decimal(str(t)) for t in values)
                x,y,z=(Decimal(str(t)) for t in index)
                if b*x<a*y and a*c*y*y<b*b*x*z:
                    return h
    return 0


def fill(p,key,row,cfg,i,j,k,opening,q,lot,debit,buy_fee):
    h=first(p,key,i,j,opening)
    part=q//(2*lot)*lot if key in 'ABC' else q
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
