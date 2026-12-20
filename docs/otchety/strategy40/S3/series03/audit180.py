"""Verify every traded fraction, price availability, slot count, and cash charges."""
import sys
import numpy as np
from unittest.mock import patch
import audit173 as audit
from audit173 import matrix,a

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
    assert np.isin(w,[0.,.5,1.] if key=='A' else [0.,2/3,1.]).all()
    np.testing.assert_array_equal(w>0,h)
    np.testing.assert_array_equal(f,np.diff(h.astype(int),axis=0,prepend=0))
    np.testing.assert_array_equal(q,np.diff(w,axis=0,prepend=0.))
    assert not ((q>0)&~r).any()
    assert np.count_nonzero(o)==record['orders'] and np.count_nonzero(f)==record['filled']
    assert int(h.sum(1).max())==record['max_slots']<=3 and w.sum(1).max()<=3
    assert (f<0).sum()==record['closed'] and h[-1].sum()==record['edge']
    cut = (q!=0)&(f==0)
    if key=='A':
        times,names = np.nonzero(cut)
        assert np.all(q[cut]==-.5) and np.all(times%9==int(label in ('exit','both')))
        assert (get('reasons')[times//9,names]==1).all()
        for t,j in np.argwhere((f==1)&(w==.5)):
            old = np.where(get('reasons')[t//9-1]==1)[0]
            assert get('reasons')[t//9,j]==2 and len(old)==1
            assert cut[9*(t//9-1)+int(label in ('exit','both')),old[0]]
    else:
        assert (q[cut]>0).all()
        if key=='E':
            assert not cut.any()
        t,j = np.nonzero(get('topups'))
        due = t+1+(t%9!=8)+int(label in ('entry','both'))
        assert set(zip(*np.nonzero(cut)))<=set(zip(due,j))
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
    if key not in ('A','B','E'):
        return regular(path,key,ledger,valid)
    book,err = {},np.zeros(2)
    assert set(ledger)==({'main'} if key=='E' else {'main','entry','exit','both'})
    with np.load(path) as z:
        np.testing.assert_array_equal(z['trades'],z['main_episodes'])
        for label,record in ledger.items():
            book[label],errors = amounts(z,label,key,record,valid)
            err = np.maximum(err,errors)
            if label in ('main','both'):
                book[label+'_double_fee'] = dict(book[label],C=2*book[label]['C'])
    return book,err


def assess(n,attempt):
    assert n==180
    states,files = check(n,attempt)
    files['VERIFY180.md'] = files['VERIFY180.md'].replace('audit173.py','audit180.py')
    return states,files


if __name__=='__main__':
    with patch.object(matrix,'inspect',inspect),patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
