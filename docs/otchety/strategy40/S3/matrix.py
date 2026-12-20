"""Reconcile stored positions against the observed H1 mask, including partial days."""
import json
import numpy as np
import pandas as pd
import audit70 as a


def observations(dates):
    path = a.RUN/'s3-70/h1.parquet'
    a.require(a.digest(path)==json.loads(a.Path(__file__).with_name('INPUT70.json').read_text())
              ['local']['h1'],'panel fingerprint')
    h = pd.read_parquet(path,columns=['datetime','ticker'])
    days = pd.DatetimeIndex(h.datetime.dt.normalize().unique()).sort_values()
    a.require(len(days)==1909 and np.array_equal(days.values[-len(dates):].astype('datetime64[D]'),dates),
              'date alignment')
    rows = days.get_indexer(h.datetime.dt.normalize())*9 + h.datetime.dt.hour.to_numpy()-10
    cols = pd.Index(a.TICKERS).get_indexer(h.ticker)
    valid = np.zeros((1909*9,17),bool)
    valid[rows,cols]=True
    a.require(valid.sum()==len(h)==291751 and (cols>=0).all(),'observed bars')
    return valid


def positions(held, valid):
    used = (held & valid).reshape(-1,9,17).sum(1)
    count = valid.reshape(-1,9,17).sum(1)
    return used*a.SCALE/np.maximum(count,1)


def inspect(path,key,ledger,valid):
    book = {}
    errors = [0.,0.]
    with np.load(path,allow_pickle=False) as archive:
        state = archive['state']
        a.require(state.dtype==np.bool_ and state.shape==valid.shape,key)
        a.require(set(ledger)==({'main','entry','exit','both'} if key in a.NAMES[:5] else {'main'}),key)
        for label,record in ledger.items():
            w = {k:archive[label+'_'+k] for k in a.DAY_FIELDS}
            held,orders,fills = (archive[label+'_'+k] for k in ('held','orders','fills'))
            a.require(held.dtype==np.bool_ and held.shape==orders.shape==fills.shape==state.shape,key)
            a.require(np.isin(orders,(-1,0,1)).all() and not orders[:144*9].any(),key)
            a.require(not held[:144*9].any() and not fills[~valid].any(),key)
            np.testing.assert_array_equal(np.diff(held.astype(int),axis=0,prepend=0),fills)
            a.require(held.sum(1).max()==record['max_slots']<=3,key)
            a.require(w['P'].sum(1).max()<=17+a.TOL,key)
            np.testing.assert_array_equal(w['M'],valid.reshape(-1,9,17).any(1))
            for x in w.values():
                a.require(x.shape==(1909,17) and np.isfinite(x).all() and not x[~w['M']].any(),key)
            fee = np.abs(fills).reshape(-1,9,17).sum(1)*.0005*a.SCALE
            for i,(name,expected) in enumerate((('P',positions(held,valid)),('C',fee))):
                a.equal(w[name],expected,key+name)
                errors[i] = max(errors[i],np.abs(w[name]-expected).max())
            a.equal(w['E'],(fills>0).reshape(-1,9,17).sum(1)*a.SCALE,key)
            a.equal(record['total_pp'],a.PP*a.net(w).sum(),key)
            a.require(np.count_nonzero(fills)==record['filled'] and (fills<0).sum()==record['closed']
                      and np.count_nonzero(orders)==record['orders'] and held[-1].sum()==record['edge'],key)
            book[label] = {k:v[-1765:] for k,v in w.items()}
    for label in ('main','both'):
        if label in book:
            book[label+'_double_fee'] = {**book[label],'C':book[label]['C']*2}
    return book,errors
