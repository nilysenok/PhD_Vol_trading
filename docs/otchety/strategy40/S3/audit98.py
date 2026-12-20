"""Reconcile risk budgets and monetary components for each weighted fill."""
from unittest.mock import patch
import sys
import numpy as np
import mixed
from mixed import a, BASE, HALVES
import matrix

original = matrix.inspect


def inspect(path,key,ledger,valid):
    if key in ('K0','K1'):
        return original(path,key,ledger,valid)
    book = {}
    err = np.zeros(2)
    with np.load(path) as z, np.load(path.with_name('K1.npz')) as ref:
        for label,record in ledger.items():
            w = {k:z[label+'_'+k] for k in a.DAY_FIELDS}
            held = z[label+'_held']
            weight = z[label+'_weight']
            change = np.diff(weight,axis=0,prepend=0.)
            a.require((weight>0).shape==valid.shape and np.array_equal(weight>0,held),'signs')
            a.require((weight>=0).all() and (weight<=1).all() and weight.sum(1).max()<=3,'bounds')
            a.require(not change[~valid].any() and not weight[:144*9].any(),'valid dates')
            fills = z[label+'_fills']
            np.testing.assert_array_equal(held,np.cumsum(fills,axis=0))
            a.require(np.isin(weight,(0.,.5,1.) if key=='B' else (0.,1.)).all(),'steps')
            a.require(not ((change>0)&(fills!=1)).any(),'buy size')
            verify_sales(z,key,label,weight,valid)
            buys = z[label+'_fills']>0
            entry = np.where(buys,weight,0)
            def daily(x):
                return x.reshape(-1,9,17).sum(1)*a.SCALE
            count = valid.reshape(-1,9,17).sum(1)
            position = daily(np.where(valid,weight,0))/np.maximum(count,1)
            fee = daily(abs(change))*.0005
            for i,(name,expected) in enumerate((('P',position),('C',fee))):
                a.equal(w[name],expected,label+name)
                err[i] = max(err[i],np.abs(w[name]-expected).max())
            a.equal(w['E'],daily(entry),key+' entries')
            a.equal(w['M'],count>0,key+' observations')
            a.equal(a.PP*a.net(w).sum(),record['total_pp'],key+' net')
            a.require(record['closed']==(z[label+'_fills']<0).sum() and record['edge']==held[-1].sum(),'ledger')
            book[label] = {k:v[-1765:] for k,v in w.items()}
        for s in ('main','both'):
            book[s+'_double_fee'] = {**book[s],'C':book[s]['C']*2}
        trades = z['trades']
        a.equal(trades[:,3].sum(),100*(z['gross']-z['fee']).sum(),'trade net')
    return book,err


def verify_sales(z,key,label,weight,valid):
    delay = int(label in ('both','exit'))
    orders = z[label+'_orders']
    fills = z[label+'_fills']
    right = z['rights']
    prices = z['o']
    close = z['c']
    n = len(weight)
    multi = z['split']
    hour = z['hour']
    charged = np.zeros_like(weight)
    # Walk each holding independently, starting from the earlier liquidation reason.
    for j in range(weight.shape[1]):
        buys = np.where(fills[:,j]>0)[0]
        events = np.flatnonzero(orders[:,j]<0)
        losses = np.flatnonzero(right[:-1,j]&~right[1:,j])+1
        for start in buys:
            u = next((e for e in events if e>=start-1),n)
            boundary = next((e for e in losses if e>start),n)
            due = u+1+int(u%9!=8)+delay
            if u>=boundary:
                due = n+1
            if key=='C' and due<n and hour[u,j]>=0:
                due += (hour[u,j]-due)%9
            value = 1.
            for t in range(start,n):
                if valid[t,j]:
                    if t>=boundary+delay:
                        break
                    if t>=due:
                        if t>=boundary or key=='C':
                            break
                        if key=='A' and (t>=due+2 or prices[t,j]>=.997*close[u,j]):
                            break
                        if key=='B':
                            if t>due or not multi[u,j]:
                                break
                            value = .5
                charged[t,j] = value
    np.testing.assert_array_equal(weight,charged)


def effects(n,attempt):
    folder = BASE/str(n)/attempt
    with np.load(folder/'K1.npz') as z:
        base = {(j,i):(u,v) for j,i,u,v,_ in z['trades']}
    print('| Вариант | Позже | Долей по 1/2 | Пропуски O при ожидании | Перенос, п. п. | Без пары к К1 | Новые | Потерянные |')
    print('|---|---|---|---|---|---|---|---|')
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            trades = {(j,i):(u,v) for j,i,u,v,_ in z['trades']}
            common = trades.keys()&base.keys()
            pushed = sum(trades[k][0]>base[k][0] for k in common)
            same = sum(trades[k][1]-base[k][1] for k in common)
            new,lost = trades.keys()-common,base.keys()-common
            other = sum(trades[k][1] for k in new)-sum(base[k][1] for k in lost)
            half = ((np.diff(z['main_weight'],axis=0,prepend=0)==-.5)&(z['main_weight']==.5)).sum()
            miss = np.count_nonzero((z['main_checks']>=0)&~np.isfinite(z['o']))
            print(f'| {key} | {pushed} | {half} | {miss} | {same:+.3f} | {other:+.3f} | {len(new)} | {len(lost)} |')


if __name__=='__main__':
    n,attempt = int(sys.argv[1]),sys.argv[2]
    base_assess = mixed.assess
    def assess(i,j):
        verdict,files = base_assess(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('mixed.py','audit98.py')
        return verdict,files
    with patch.object(matrix,'inspect',inspect),patch.object(mixed,'assess',assess):
        mixed.main(n,attempt)
    effects(n,attempt)
