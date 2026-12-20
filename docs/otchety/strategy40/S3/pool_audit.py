"""Reconcile risk budgets and monetary components for each weighted fill."""
from unittest.mock import patch
import sys
import numpy as np
import mixed
from mixed import a, BASE, HALVES
import matrix

original = matrix.inspect


def inspect(path,key,ledger,valid):
    with np.load(path) as header:
        if 'pair' not in header and 'main_weight' not in header:
            if key in ('K0','K1','A','B','C'):
                return original(path,key,ledger,valid)
            a.require(len(ledger)==4,'component scenarios')
    book = {}
    err = np.zeros(2)
    with np.load(path) as z:
        for label,record in ledger.items():
            w = {k:z[label+'_'+k] for k in a.DAY_FIELDS}
            held = z[label+'_held']
            weight = z[label+'_weight'] if label+'_weight' in z else held.astype(float)
            change = np.diff(weight,axis=0,prepend=0.)
            a.require((weight>0).shape==valid.shape and np.array_equal(weight>0,held),'signs')
            a.require((weight>=0).all() and (weight<=1).all() and weight.sum(1).max()<=3,'bounds')
            a.require(not change[~valid].any() and not weight[:144*9].any(),'valid dates')
            fills = z[label+'_fills']
            np.testing.assert_array_equal(held,np.cumsum(fills,axis=0))
            a.require(np.count_nonzero(fills)==record['filled'],'fill count')
            a.require(np.count_nonzero(z[label+'_orders'])==record['orders'],'order count')
            if 'pair' in z:
                first,second = z['pair']
                with np.load(path.with_name(first+'.npz')) as p,np.load(path.with_name(second+'.npz')) as q:
                    a.equal(weight,.5*p[label+'_held']+.5*q[label+'_held'],'pooled weight')
                    a.equal(w['G'],.5*p[label+'_G']+.5*q[label+'_G'],'pooled gross')
                    a.require((w['C']<=.5*(p[label+'_C']+q[label+'_C'])+1e-12).all(),'net fee')
            a.require(held.sum(1).max()<=3,'names')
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


def effects(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    first = dates<np.datetime64('2019-01-01')
    def book(key):
        with np.load(folder/(key+'.npz')) as z:
            return z['gross']-z['fee'],z['fee']
    items = sorted(p.stem for p in folder.glob('*.npz') if p.stem not in ('A','B','C','K0','K1'))
    print('| Вариант | Контроль | Итог контроля | Разность до 2019 | Разность с 2019 |')
    print('|---|---|---|---|---|')
    for key in 'ABC':
        net,fee = book(key)
        for ref in items:
            other,_ = book(ref)
            d = (net-other)*100
            print(f'| {key} | {ref} | {100*other.sum():+.3f} | {d[first].sum():+.3f} | {d[~first].sum():+.3f} |')
    for key in ['A','B','C',*items]:
        with np.load(folder/(key+'.npz')) as z:
            if 'pair' not in z:
                continue
            p,q = z['pair']
            nominal = .5*(book(p)[1]+book(q)[1])
            actual = book(key)[1]
            print()
            print(f"У {key} плата двух долей до сведения {100*nominal.sum():.5f}, "
                  f"после сведения {100*actual.sum():.5f}, сбережено {100*(nominal-actual).sum():.5f}.")


if __name__=='__main__':
    n,attempt = int(sys.argv[1]),sys.argv[2]
    base_assess = mixed.assess
    def assess(i,j):
        verdict,files = base_assess(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('mixed.py','pool_audit.py')
        return verdict,files
    with patch.object(matrix,'inspect',inspect),patch.object(mixed,'assess',assess):
        mixed.main(n,attempt)
    effects(n,attempt)
