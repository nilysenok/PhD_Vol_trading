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
            verify_entries(z,ref,key,label,weight,valid)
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


def verify_entries(z,ref,key,label,weight,valid):
    delay = 1+int(label in ('both','entry'))
    fills = z[label+'_fills']
    buys = np.where(fills>0)
    t,j = np.where(z[label+'_orders']>0)
    due = t+delay+(t%9!=8)
    valid_due = due<len(weight)
    lookup = np.full_like(z['o'],-1,int)
    lookup[due[valid_due],j[valid_due]] = t[valid_due]
    decisions = lookup[buys]
    a.require((decisions>=0).all(),'orphan')
    expected = np.zeros_like(weight)
    if key=='A':
        expected = z[label+'_held'].astype(float)
        a.require((z['o'][buys]<=z['c'][decisions,buys[1]]*1.003).all(),'price')
        void = np.where(z[label+'_checks'])
        a.require((z['o'][void]>z['c'][lookup[void],void[1]]*1.003).all(),'rejections')
    else:
        np.testing.assert_array_equal(fills,ref[label+'_fills'])
        state,rights,month = z['state'],z['rights'],z['month']
        for q,(i,col) in enumerate(zip(*buys)):
            end = i+1
            while end<len(fills) and fills[end,col]!=-1:
                end += 1
            if key=='C':
                expected[i:end,col] = z['scale'][decisions[q],col]
            else:
                expected[i:end,col] = .5
                t = i+1
                last = i if t%9==0 else i-1
                if t<end and month[t]==month[i] and rights[t,col] and valid[t,col] and state[last,col]:
                    expected[t:end,col] = 1.
    np.testing.assert_array_equal(expected,weight)


def effects(n,attempt):
    folder = BASE/str(n)/attempt
    with np.load(folder/'K1.npz') as z:
        base = {(j,i):v for j,i,u,v,_ in z['trades']}
    print('| Вариант | Отказы по цене | Входов неполным весом | Пополнено | Совпавшие к К1 | Новые | Сумма новых | Выпало | Сумма выпавших |')
    print('|---|---|---|---|---|---|---|---|---|')
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            trades = {(j,i):v for j,i,u,v,_ in z['trades']}
            common = trades.keys()&base.keys()
            same = sum(trades[k]-base[k] for k in common)
            new,lost = trades.keys()-common,base.keys()-common
            more = sum(trades[k] for k in new)
            less = sum(base[k] for k in lost)
            void = z['main_checks'].sum()
            weight = z['main_weight']
            small = (weight[z['main_fills']>0]<1).sum()
            top = ((np.diff(weight,axis=0,prepend=0)>0)&(z['main_fills']==0)).sum()
            print(f'| {key} | {void} | {small} | {top} | {same:+.3f} | {len(new)} | {more:+.3f} | {len(lost)} | {less:+.3f} |')


if __name__=='__main__':
    n,attempt = int(sys.argv[1]),sys.argv[2]
    base_assess = mixed.assess
    def assess(i,j):
        verdict,files = base_assess(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('mixed.py','audit99.py')
        return verdict,files
    with patch.object(matrix,'inspect',inspect),patch.object(mixed,'assess',assess):
        mixed.main(n,attempt)
    effects(n,attempt)
