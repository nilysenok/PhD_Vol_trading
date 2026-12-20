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
            for field in ('held','orders','fills'):
                f = label+'_'+field
                np.testing.assert_array_equal(z[f],ref[f])
            held = z[label+'_held']
            weight = z[label+'_weight']
            change = np.diff(weight,axis=0,prepend=0.)
            a.require((weight>0).shape==valid.shape and np.array_equal(weight>0,held),'signs')
            a.require((weight>=0).all() and (weight<=1).all() and weight.sum(1).max()<=3,'bounds')
            a.require(not change[~valid].any() and not weight[:144*9].any(),'valid dates')
            events = z[label+'_checks']
            adjust = (z[label+'_fills']==0)&(change!=0)
            a.require(np.isin(weight,(0.,.5,1.)).all(),'steps')
            a.require(int(events[:,4].sum())==adjust.sum(),'executed revisions')
            a.require((events[:,4]<=events[:,3]).all() and (events[:,3]<=events[:,2]).all(),'requests')
            a.require(np.all(weight[z[label+'_fills']>0]==1),'initial size')
            for sign,offset in ((1,int(label in ('both','entry'))),(-1,int(label in ('both','exit')))):
                ii = np.where(adjust & (sign*change>0))[0]
                a.require(np.all(ii%9==offset),'execution slot')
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
        base = ref['trades']
        np.testing.assert_array_equal(trades[:,[0,1,2,4]],base[:,[0,1,2,4]])
        initial = z['main_weight'][trades[:,1].astype(int),trades[:,0].astype(int)]
        np.testing.assert_array_equal(initial,np.ones_like(initial))
        checks = z['main_checks']
        np.testing.assert_array_equal(checks[:,:2],trades[:,:2])
        unchanged = checks[:,4]==0
        a.equal(trades[unchanged,3],base[unchanged,3],'unchanged trades')
        delta = trades[:,3]-base[:,3]
        a.equal(delta.sum(),100*((z['gross']-z['fee'])-(ref['gross']-ref['fee'])).sum(),'trade net')
    return book,err


def effects(n,attempt):
    folder = BASE/str(n)/attempt
    with np.load(folder/'K1.npz') as z:
        base = z['trades']
    print('| Вариант | Покупки | Дожили до проверки | Получили сигнал | Снижено | Восстановлено | Упущено | Сэкономлено |')
    print('|---|---|---|---|---|---|---|---|')
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            checks = z['main_checks']
            delta = z['trades'][:,3]-base[:,3]
            counts = [len(checks),*(int((checks[:,i]>0).sum()) for i in (2,3,4)),int((checks[:,4]>1).sum())]
            print('|',key,'|',' | '.join(map(str,counts)),'|',
                  f'{-delta[delta<0].sum():.3f} | {delta[delta>0].sum():.3f} |')


if __name__=='__main__':
    n,attempt = int(sys.argv[1]),sys.argv[2]
    base_assess = mixed.assess
    def assess(i,j):
        verdict,files = base_assess(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('mixed.py','audit92.py')
        return verdict,files
    with patch.object(matrix,'inspect',inspect),patch.object(mixed,'assess',assess):
        mixed.main(n,attempt)
    effects(n,attempt)
