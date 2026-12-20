"""One ledger per name. A later order requires a settled first sale."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from book import charge,price
from series07.orders import submit
from series07.late import fall
from .rules350 import initial,source,block,evening,coverage,VARIABLE,MATCH,pairs,FILES

GROUPS=[tuple(g) for g in ('A','B','C','TU','X')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def midday(p):
    where=np.zeros(p.present.shape[:2],int)
    for start in range(19,29,3):
        where[(where==0)&fall(p,start,start+3)]=start+3
    return where


def place(p,k,i,j,t,budget,lot,cfg,row):
    if k!='C' or row['phase']==1:
        return submit(p,k,i,j,t,budget,lot,cfg,row)
    assert t==2+cfg.delay
    sale=p.first_leg[k,row['trigger_day'],j]['x']
    guard=min(Decimal(str(sale)),Decimal(str(p.close[i,j,1]))*Decimal('1.005'))
    q=int(budget//(price(guard,cfg.bp)*lot))*lot
    row['posted'],row['guard']=q,float(guard)
    if q==0:
        row['status']='sub_lot'
    elif not p.present[i,j,t]:
        row['status']='no_open'
    elif p.open[i,j,t]>=sale or Decimal(str(p.open[i,j,t]))>guard:
        row['status']='guard'
    else:
        return p.open[i,j,t],price(p.open[i,j,t],cfg.bp),q


def setup(p,src,h,n,hits):
    r=initial(p,src,h,n,{},False)
    p.first_leg={}
    p.adjust,p.submit=True,place
    p.extra_fields.extend([('phase','i1'),('effective','i1'),('source_sell','i2')])
    first=p.prepare
    base=r['T']
    for k in 'ABC':
        lag=6 if k=='C' else 5
        after=np.roll(base.signal,lag,0)
        assert not (base.signal&after).any()
        e=base.signal|after
        late=np.where(hits>0,hits,31) if k=='B' else 2
        p.entries[k]=np.where(after,late,p.entries['T'])
        p.trigger[k]=np.where(after,np.roll(p.trigger['T'],lag,0),p.trigger['T'])
        def merged(v):
            return np.where(after,np.roll(v,lag,0),v)
        r[k]=replace(base,signal=e,accept=e,reference=merged(base.reference),shock=merged(base.shock),
                     scale=merged(base.scale),anchor=np.where(after,54*(8-lag)+8,224))
    def prepare(p,k,row,cfg,earlier):
        d,j=row['day'],row['j']
        t=p.trigger[k][p.first+d,j]
        row['phase'],row['effective'],row['source_sell']=1,1,-1
        if d==t:
            first(p,k if k in 'TUX' else 'T',row,cfg,earlier)
            if k in 'ABC':
                p.first_leg[k,t,j]=row
            return
        prev=p.first_leg[k,t,j]
        row['phase'],row['trigger_day'],row['release'],row['nday']=2,t,t+8,prev['nday']
        i=p.first+d
        reason='order'
        if not prev['q']:
            reason='no_first'
        else:
            assert t+int(prev['sell'])//54<d
            row['source_sell']=prev['sell']%54
            f=p.close[i,j,1]
            if prev['nday']>=0:
                reason='N'
            elif k=='B' and not hits[i,j]:
                reason='no_hit'
            elif not np.isfinite(p.close[i,j,p.entries[k][i,j]-1]):
                reason='no_guard'
            elif k=='C' and f>=prev['x']:
                reason='no_confirm'
        row['reason'],row['effective']=reason,int(reason=='order')
    def execute(p,k,i,j,o,q,cost,cfg,limit):
        return 224 if k=='U' and n[i:i+4,j].any() else limit
    p.prepare,p.execute=prepare,execute
    return r


def rules(p):
    return setup(p,*source(p),block(p,evening(p)[2],5),midday(p))


def residual(p,r):
    if not r['q']:
        return 0.
    i=p.first+int(r['day'])
    change=p.market[i+r['sell']//54,r['sell']%54,0]/p.market[i,r['buy'],0]-1
    return r['net']-r['debit']*change


def breakdown(p,x,u,t,cfg):
    first=x[x['phase']==1]
    second=x[x['phase']==2]
    fields='unchanged changed absent repeat complete skip year boundary first later gross fee slip size missed new'.split()
    out=np.zeros((len(t),len(fields)),np.int64)
    excess=np.zeros(2)
    assert len(first)==len(second)==len(u)==len(t)
    for z,a,b,c,d in zip(out,first,second,u,t):
        assert len({(v['trigger_day'],v['j']) for v in [a,b,c,d]})==1
        h=int(a['day']>=p.split)
        shared=a['q']>0 and d['q']>0
        if shared:
            assert a['buy']==d['buy'] and a['o']==d['o'] and a['x']==d['x']
            z[int(a['q']!=d['q'])]=1
            adjusted=((residual(p,a)+residual(p,b))/a['debit']-residual(p,c)/c['debit'])
            if np.isfinite(adjusted):
                excess[h]+=adjusted*min(a['debit'],c['debit'])/100
                z[4]=int(b['q']>0)
        z[2]=int(not a['q'])
        z[8:10]=a['net']-d['net'],b['net']
        if b['q']:
            z[6]=int(p.days[a['day']].year!=p.days[b['day']].year)
            z[7]=int(a['day']<p.split<=b['day'])
        if shared and b['q']:
            assert c['x']==b['x'] and c['sell']==b['sell']+(b['day']-a['day'])*54
            q=int(min(a['q'],b['q'],c['q']))
            sale,exit_fee=charge(q,price(a['x'],-cfg.bp))
            entry,entry_fee=charge(q,price(b['o'],cfg.bp))
            gross=charge(q,price(a['x'],0))[0]-charge(q,price(b['o'],0))[0]
            z[3],z[10],z[11],z[12]=1,gross,entry_fee+exit_fee,gross-sale+entry
            z[13]=b['net']-c['net']+d['net']-(sale-entry-entry_fee-exit_fee)
        else:
            z[5]=int(c['sell']!=d['sell'])
            z[14:]=c['net']-d['net'],b['net']
        assert z[8]+z[10]-z[11]-z[12]+z[13]-z[14]+z[15]==a['net']+b['net']-c['net']
    totals=np.stack([m.sum(0) for m in np.split(out,[np.searchsorted(t['day'],p.split)])])
    return dict(adjusted=excess,**{k:v if i<8 else v/100 for i,(k,v) in enumerate(zip(fields,totals.T))})


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T'])}
    for k in 'ABC':
        z=extra[k]=breakdown(p,b[k],b['U'],b['T'],cfg)
        for label,r in [('short','T'),('frequent','X')]:
            z[label]=[a.sum()/100 for a in np.split(arr[k]['net']-arr[r]['net'],[p.split])]
    return extra


def checks(k,s):
    v=s['base']['extra'][k]
    return dict(cont=min(v['gross']-v['fee']-v['slip'])>0,short=min(v['short'])>0,
                relative=min(v['adjusted'])>0)


def power(k,s):
    return coverage(s,'TUX') and min(s['extra'][k]['complete'])>=20
