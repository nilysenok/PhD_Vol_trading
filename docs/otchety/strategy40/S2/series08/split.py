"""One buy, optional partial exit, then one liquidation. Prices in rubles, cash in kopecks."""
from decimal import Decimal
import numpy as np
from book import price,cents,charge

FIELDS=[('trim_q','i8'),('trim_due','i2'),('trim_sell','i2'),('trim_price','f8'),
        ('trim_credit','i8'),('trim_fee','i8'),('fee_buy','i8'),('fee_final','i8'),
        ('trim_bars','i2'),('trim_miss','?')]


def fill(p,key,row,cfg,i,j,k,opening,q,lot,debit,buy_fee):
    due=224
    if key!='X' and not p.n[i:i+4,j].any() and not (key=='T' and p.fixed):
        due=440
        when,part=p.choose(p,key,i,j,opening,q,lot,cfg)
        assert 0<=part<=q and part%lot==0
        if part:
            h,slot=divmod(when,54)
            assert 4<=h<8
            row['trim_due'],row['trim_target']=when,part
            available=np.flatnonzero(p.present[i+h,j,slot:53])
            if not len(available):
                row['trim_miss']=True
            elif part==q:
                due=when
            else:
                t=slot+int(available[0])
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


from k12dev import past
from series07.rules332 import setup,source,block,evening,trade,GROUPS,coverage,VARIABLE
from .horizon import FILES as OLD

FILES=(*OLD,'split.py','verify_split.py','test_split.py')
PAIRS=[(k,'U',0.) for k in 'ABC']


def build(p,src,h,n,choose,fixed):
    rules=setup(p,src,h,n)
    p.raw=src.reference
    p.fixed=fixed
    p.extra_fields.extend([*FIELDS,('trim_target','i8')])
    p.vol8=past(np.where(p.present[:,:,-1],p.volume[:,:,8],np.nan),20,40)
    p.special_fill,p.choose=fill,choose
    return rules


def make(p,choose,fixed=True):
    return build(p,*source(p),block(p,evening(p)[2],5),choose,fixed)


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        sold=x['trim_q']>0
        parts=x['day']<p.split,x['day']>=p.split
        adj=np.zeros(2)
        for a in x[x['q']>0]:
            d=int(a['day'])
            t=d+int(a['trim_sell'])//54
            f=d+int(a['sell'])//54
            retained=1-int(a['trim_q'])/int(a['q'])
            cost=a['debit']*(p.rf[d+1:t+1].sum()+retained*p.rf[t+1:f+1].sum())
            adj[int(d>=p.split)]+=(a['net']-cost)/100
        v=extra[k]=dict(adjusted=adj,reduced=[(sold&m).sum() for m in parts],
                     ready=(x['trim_due']>0).sum(),miss=x['trim_miss'].sum(),
                     fees=[x[f].sum()/100 for f in ('fee_buy','trim_fee','fee_final')])
        if k not in 'ABC':
            continue
        for z in 'TU':
            for field in ('day','j','buy','guard','posted','q','o','debit','fee_buy'):
                assert np.array_equal(x[field],b[z][field])
        v.update(profit=[[(x['net']-b[h]['net'])[m].sum()/100 for m in parts] for h in 'TU'],
                 frequent=[s.sum()/100 for s in np.split(arr[k]['net']-arr['X']['net'],[p.split])])
        if p.fixed:
            cut=np.where(x['sell']<440,x['q'],x['trim_q'])
            q=x['q'].clip(min=1)
            diff=x['net']-b['U']['net']-cut/q*(b['T']['net']-b['U']['net'])
            assert np.max(abs(diff))<=4.001
            v.update(rounding=diff.sum()/100,rounding_max=np.max(abs(diff))/100)
    return extra


def checks(k,s):
    t=s['base']['extra']
    return dict(cash=np.min(t[k]['profit'])>0,
                interest=all(min(t[k]['adjusted']-t[h]['adjusted'])>0 for h in 'TU'),
                frequent=min(t[k]['frequent'])>0)


def power(k,s):
    return coverage(s,'TUX') and min(s['extra'][k]['reduced'])>=10
