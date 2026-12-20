"""Reconcile risk budgets and monetary components for each weighted fill."""
from unittest.mock import patch
import sys
import numpy as np
import s3audit as audit
from s3audit import a, BASE, HALVES
import matrix

original = matrix.inspect


def inspect(path,key,ledger,valid):
    if key in ('K0','K1'):
        return original(path,key,ledger,valid)
    available = {p.stem for p in path.parent.glob('*.npz')}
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
            a.require(np.isin(weight,(0.,.5,1.)).all(),'steps')
            a.require(not ((change>0)&(fills!=1)).any(),'buy size')
            a.require(not ((fills>0)&~z['rights']).any(),'new rights')
            a.require((held.sum(1).max()==record['max_slots']<=3),'places')
            a.require(not ((fills!=0)&~valid).any(),'observed open')
            a.require(record['filled']==np.count_nonzero(fills),'fills')
            a.require(record['orders']==np.count_nonzero(z[label+'_orders']),'orders')
            if 'B'==key and 'D' in available and label=='main':
                with np.load(path.with_name('D.npz')) as full:
                    np.testing.assert_array_equal(held,full['main_held'])
                    expected = full['trades'][:,3]
                    rows = z['trades']
                    scale = weight[rows[:,1].astype(int),rows[:,0].astype(int)]
                    a.equal(rows[:,3],expected*scale,'paired income')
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
            if s not in book:
                continue
            book[s+'_double_fee'] = {**book[s],'C':book[s]['C']*2}
        trades = z['trades']
        a.equal(trades[:,3].sum(),100*(z['gross']-z['fee']).sum(),'trade net')
    return book,err


if __name__=='__main__':
    base_assess = audit.assess

    def assess(i,j):
        verdict,files = base_assess(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('s3audit.py','s3weight.py')
        return verdict,files

    with patch.object(matrix,'inspect',inspect),patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
