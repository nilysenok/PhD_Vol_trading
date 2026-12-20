"""Verify every traded fraction, price availability, slot count, and cash charges."""
import sys
import numpy as np
from unittest.mock import patch
import audit4 as audit
from audit4 import matrix,a

regular = matrix.inspect
check = audit.assess


def amounts(z,label,key,record,valid):
    def get(f):
        return z[label+'_'+f]
    d = {k:get(k) for k in a.DAY_FIELDS}
    for v in d.values():
        assert v.shape==(len(valid)//9,17) and np.isfinite(v).all() and not v[~d['M']].any()
    w,f,h,r,q,o = map(get,['weight','fills','held','rights','rebalance','orders'])
    assert h.dtype==bool and valid.shape==h.shape==w.shape==f.shape==r.shape==q.shape==o.shape
    assert np.isin(o,[-1,0,1]).all() and not o[:144*9].any()
    assert not w[:144*9].any() and not q[~valid].any()
    assert np.isin(w,[0.,.5,1.]).all()
    np.testing.assert_array_equal(w>0,h)
    np.testing.assert_array_equal(f,np.diff(h.astype(int),axis=0,prepend=0))
    np.testing.assert_array_equal(q,np.diff(w,axis=0,prepend=0.))
    assert not ((q>0)&~r).any()
    assert np.count_nonzero(o)==record['orders'] and np.count_nonzero(f)==record['filled']
    assert int(h.sum(1).max())==record['max_slots']<=3 and w.sum(1).max()<=3
    assert (f<0).sum()==record['closed'] and h[-1].sum()==record['edge']
    cut = (q!=0)&(f==0)
    for flag,sign in [('reductions',-1),('topups',1)]:
        ins = get(flag)
        assert not ins[:144*9].any() and not ins.reshape(-1,9,17)[:,1:].any()
        offset = int(label in (('entry','both') if sign==1 else ('exit','both')))
        u,j = np.nonzero(ins)
        mask = cut&(sign*q>0)
        t,y = np.nonzero(mask)
        assert set(zip(t,y))<=set(zip(u+offset,j))
        assert np.all(q[mask]==.5*sign)
        before = w[u-1,j]
        target = 1 if sign==-1 else .5
        occurs = valid[u+offset,j]&h[u+offset,j]&(before==target)
        np.testing.assert_array_equal(mask[u+offset,j],occurs)
    def total(v):
        return v.reshape(-1,9,17).sum(1)
    count = total(valid)
    expected = dict(P=total(w*valid)*a.SCALE/np.maximum(count,1),C=.0005*total(abs(q))*a.SCALE,
                    M=count>0,E=total(w*(f>0))*a.SCALE)
    for k,v in expected.items():
        a.equal(v,d[k],k)
    a.equal(a.PP*a.net(d).sum(),record['total_pp'],key)
    a.equal(get('episodes')[:,3].sum(),record['total_pp'],key)
    return {k:v[-1765:] for k,v in d.items()},[np.max(abs(expected[k]-d[k])) for k in ('P','C')]


def inspect(path,key,ledger,valid):
    if key not in tuple('ABCDEF'):
        return regular(path,key,ledger,valid)
    book,err = {},np.zeros(2)
    assert set(ledger)==({'main'} if key in 'DEF' else {'main','entry','exit','both'})
    with np.load(path) as z:
        np.testing.assert_array_equal(z['trades'],z['main_episodes'])
        for label,record in ledger.items():
            book[label],errors = amounts(z,label,key,record,valid)
            err = np.maximum(err,errors)
            if label in ('main','both'):
                book[label+'_double_fee'] = dict(book[label],C=2*book[label]['C'])
    return book,err


def assess(n,attempt):
    assert 221<=n<=225
    states,files = check(n,attempt)
    files[f'VERIFY{n}.md'] = files[f'VERIFY{n}.md'].replace('audit4.py','auditHalf4.py')
    return states,files


if __name__=='__main__':
    with patch.object(matrix,'inspect',inspect),patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
