"""One position per stock, no cash reuse through the liquidation date."""
from decimal import Decimal
import numpy as np
from k12dev import cap,M
from book import FIELDS,allowance,price,cents,charge,Rule

EXTRA=[('future_net','i8',(10,)),('future_bars','i2',(10,)),('marks','f8',(10,)),('due','i2'),
       ('early_due','i2'),('early_miss','?')]
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def block(p,events,horizon):
    use=np.zeros_like(events)
    for i in range(p.first,len(events)-horizon):
        use[i]=events[i]&~use[max(0,i-horizon):i].any(0)
    return use


def order(p,z,s,e,deadline,entry=46):
    return Rule(p.close[:,:,45],z,s,e,e,np.full_like(z,np.inf),
                np.broadcast_to(deadline,z.shape),entry,52,'multi')


def fill(p,row,rule,cfg,wallet,turn,weight,key):
    d,j=int(row['day']),int(row['j'])
    i=d+p.first
    k=rule.entry+cfg.delay
    row['buy']=k
    row['sell']=-1
    if not rule.accept[i,j]:
        row['status']='filter'
        return
    lot=int(p.lot[i,j])*cfg.multiple
    row['lot']=lot
    size=weight[i,j]
    if hasattr(p,'adjust'):
        size=float(row['effective'])
        if not size:
            row['status']='filter'
            return
    avail=turn[i,j]
    if hasattr(p,'peer'):
        avail=np.minimum(avail,turn[i,p.peer[key,i,j]])
    if hasattr(p,'ceiling'):
        avail=p.ceiling(p,key,i,j,cfg,avail)
    budget=allowance(wallet,avail,cfg,size)
    row['limit']=cents(budget)
    if not lot or not budget:
        row['status']='no_budget'
        return
    if hasattr(p,'submit') and key!='D':
        result=p.submit(p,key,i,j,k,budget,lot,cfg,row)
        if result is None:
            return
        opening,paid,q=result
    else:
        if not p.present[i,j,k]:
            row['status']='no_open'
            return
        opening=p.open[i,j,k]
        paid=price(opening,cfg.bp)
        q=int(budget//(paid*lot))*lot
    if not q:
        row['status']='sub_lot'
        return
    debit,buy_fee=charge(q,paid)
    assert debit+buy_fee<=wallet
    if hasattr(p,'special_fill'):
        p.special_fill(p,key,row,cfg,i,j,k,opening,q,lot,debit,buy_fee)
        return
    if hasattr(p,'early') and p.early(p,key,i,j,opening,q,cfg):
        row['early_due']=getattr(p,'quick',51)+cfg.delay
        assert k<row['early_due']<=52
        row['early_miss']=not p.present[i,j,row['early_due']:53].any()
    if row['early_due'] and not row['early_miss']:
        h,due=0,int(row['early_due'])
    else:
        limit=int(rule.anchor[i,j])
        due=p.execute(p,key,i,j,opening,q,debit+buy_fee,cfg,limit) if hasattr(p,'execute') else limit
        assert due<=limit
        h,t=divmod(due,54)
        assert 1<=h<=10
        due=t+cfg.delay if t in (1,2,46) else t
    row['due']=54*h+due
    available=np.flatnonzero(p.present[i+h,j,due:53])
    if not len(available) and getattr(p,'fallback',False):
        if key=='C' and h<4:
            row['early_due'],row['early_miss']=row['due'],True
            h,due=4,8
            row['due']=224
            available=np.flatnonzero(p.present[i+h,j,due:53])
        if key=='A':
            while not len(available) and h<4:
                h+=1
                due=1
                available=np.flatnonzero(p.present[i+h,j,due:53])
    while not len(available) and h<5 and getattr(p,'search_forward',False):
        h+=1
        due=1
        available=np.flatnonzero(p.present[i+h,j,due:53])
    if len(available)==0:
        raise ValueError(('missing sale',d,j,h,due))
    sale=due+int(available[0])
    closing=p.open[i+h,j,sale]
    credit,sell_fee=charge(q,price(closing,-cfg.bp))
    row['q'],row['side'],row['status'],row['route']=q,1,'carry','market'
    if hasattr(p,'submit') and key in 'BU':
        row['route']='limit'
    row['o'],row['x'],row['sell']=opening,closing,h*54+sale
    row['gross']=cents(q*(Decimal(str(closing))-Decimal(str(opening))))
    row['net']=credit-sell_fee-debit-buy_fee
    row['fee'],row['debit'],row['credit']=buy_fee+sell_fee,debit,credit
    row['over_in']=q*100>p.volume[i,j,k]*cfg.participation
    row['over_out']=q*100>p.volume[i+h,j,sale]*cfg.participation
    if not h:
        row['status']='recover'
        row['bars']=p.present[i,j,k:sale].sum()
        return
    row['bars']=p.present[i,j,k:].sum()
    prior=None
    for night in range(h):
        last=p.close[i+night,j,p.present[i+night,j]][-1]
        row['marks'][night]=last
        mark=cents(q*Decimal(str(last)))
        if night:
            row['future_net'][night-1]=mark-prior
            row['future_bars'][night-1]=p.nbars[i+night,j]
        else:
            row['mark']=last
            first=mark-debit-buy_fee
        prior=mark
    row['future_net'][h-1]=credit-sell_fee-prior
    row['future_bars'][h-1]=p.present[i+h,j,:sale].sum()
    row['next_net']=row['future_net'].sum()
    row['next_bars']=row['future_bars'][0]
    assert first+row['next_net']==row['net']


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    books={}
    weights={}
    turns={}
    for k,u in rules.items():
        assert u.side==1 and u.budget=='past' and u.exit=='multi'
        d,j=np.where(u.signal[p.first:])
        books[k]=np.zeros(len(d),dtype=FIELDS+EXTRA+getattr(p,'extra_fields',[]))
        books[k]['day'],books[k]['j']=d,j
        weights[k]=np.broadcast_to(u.weight,u.signal.shape)
        assert np.all((weights[k]>=0)&(weights[k]<=1))
        turns[k]=cap(p,u.entry+cfg.delay,cfg.upper)
    assert sorted(k for g in groups for k in g)==sorted(rules)
    for group in groups:
        schedule={}
        for k in group:
            for row in books[k]:
                key=int(row['day']),int(row['j'])
                schedule.setdefault(key,[]).append((k,row))
        wallets={k:[cfg.reserve]*M for k in group}
        last={k:[-1]*M for k in group}
        pending={}
        for (d,j),jobs in sorted(schedule.items()):
            for k in group:
                if (k,j) in pending and last[k][j]<d:
                    wallets[k][j]+=pending.pop((k,j))
            money=min(cfg.reserve,*(a[j] for a in wallets.values()))
            if hasattr(p,'peer'):
                peer=p.peer[jobs[0][0],d+p.first,j]
                for h in group:
                    gain=pending.get((h,peer),0) if last[h][peer]<d else 0
                    money=min(money,wallets[h][peer]+gain)
            for k,row in jobs:
                if hasattr(p,'adjust'):
                    prior=books[k][books[k]['day']<d]
                    if getattr(p,'training',False):
                        old=books['D'][books['D']['day']<d]
                        prior=old[(old['q']>0)&(old['day']+old['sell']//54<d)]
                    row['effective']=p.adjust(p,k,d,j,prior)
                    assert 0<=row['effective']<=1
                if rules[k].accept[d+p.first,j]:
                    assert last[k][j]<d
                fill(p,row,rules[k],cfg,money,turns[k],weights[k],k)
                if row['q']:
                    last[k][j]=d+int(row['sell'])//54
                    pending[k,j]=int(row['net'])
    return books
