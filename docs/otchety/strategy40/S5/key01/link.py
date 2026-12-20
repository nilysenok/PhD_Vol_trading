"""Both rank vectors retained. Original frames are never replaced or edited."""
import hashlib
import struct
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype,is_integer_dtype,is_datetime64_ns_dtype,is_float_dtype
from rank01.order import audit,edge,nbest,verdict,exact,equal,RANK,SELECT,EPS
from r05_adapter import PAPERS,TRADE,END,require
from capital05_money import WEIGHT

DT = np.dtype('<i4')


def schema(frame,ranked=False,selected=False):
    for k in ('trade_id','barov','rank') if ranked else ('trade_id','barov'):
        require((is_integer_dtype(frame[k]) and not is_bool_dtype(frame[k]) or
                k=='barov' and not len(frame)) and frame[k].notna().all(),'integer field '+k)
    if ranked:
        require(is_bool_dtype(frame.removed) and frame.removed.notna().all(),'removed bool')
    if not len(frame):
        return
    for k in ('vhod','vyhod','deduction_day') if selected else ('vhod','vyhod'):
        require(is_datetime64_ns_dtype(frame[k]),'timestamp '+k)
        if k!='vyhod':
            require(frame[k].notna().all(),'missing '+k)
        defined = frame[k].dropna()
        require((defined>=TRADE).all() and (defined<END+pd.Timedelta(days=1)).all(),'bound '+k)
    mask = frame.vyhod.notna()
    require((frame.vyhod[mask]>frame.vhod[mask]).all() and (frame.barov>0).all() and
            frame.ticker.isin(PAPERS).all() and frame.storona.eq('long').all(),'trade shape')
    for k in ('cena_vhoda','cena_vyhoda','ves','rezultat'):
        require(is_float_dtype(frame[k]),'cash type '+k)
        series = frame.loc[mask,k] if k=='cena_vyhoda' else frame[k]
        require(np.isfinite(series).all() and (k=='rezultat' or (series>0).all()),'cash '+k)


def own(tables):
    schema(tables['trades'])
    schema(tables[RANK],True)
    schema(tables[SELECT],True,True)
    d = tables['dni']
    require(d.den.notna().all() and (d.den<=END).all() and set(d.ticker)<=set(PAPERS),'days')


def fingerprint(rows):
    keys = hashlib.sha256()
    for r in rows.itertuples():
        t = r.ticker.encode()
        keys.update(struct.pack('<iqB',int(r.trade_id),int(r.vhod.value),len(t))+t)
    return keys.hexdigest()


def validate(blob,x,y):
    n = len(x)
    require(len(blob)==12*n,'length')
    ids,first,second = np.frombuffer(blob,dtype=DT).reshape((n,3)).T
    require(np.array_equal(ids,np.arange(n)),'trade_id vector')
    for places,source in ((first,x),(second,y)):
        require(np.array_equal(np.sort(places),np.arange(1,n+1)) and
                np.array_equal(ids[np.argsort(places)],source.trade_id.to_numpy()) and
                np.array_equal(places[source.trade_id.to_numpy(int)],source['rank'].to_numpy()),'order replay')
    return int(np.count_nonzero(first!=second))


def link(left,right,size=False,prior=None):
    own(left)
    own(right)
    info = audit(left,right,size)
    status = verdict(info)
    require(status in ('IDENTICAL_ORDER','PERMUTATION'),status)
    if prior is not None:
        require(dict(info,decision=status)==prior,'diag mismatch')
    x,y = left[RANK],right[RANK]
    n = len(x)
    factor = WEIGHT if size else 1.
    left_rank = x.rezultat.to_numpy(float)*factor
    right_rank = y.rezultat.to_numpy(float)
    require(np.max(np.abs(left_rank-right_rank),initial=0.)<=EPS,'cash by rank')
    for p in (1,5,10):
        count = nbest(n,p)
        for q in (left_rank,right_rank):
            gap = edge(q,count)
            require(gap is None or not gap['uncertain'],'scaled boundary')
        require(set(x.trade_id.iloc[:count])==set(y.trade_id.iloc[:count]),'removed at '+str(p))
    require(info['selected_order_delta']==0,'W5 order')
    a = x.sort_values('trade_id').reset_index(drop=True)
    b = y.sort_values('trade_id').reset_index(drop=True)
    require(set(a)==set(b),'columns')
    money = {'rezultat'} if not size else {'rezultat','ves','prichina'}
    exact(a,b,set(a)-money-{'rank'})
    values = a.rezultat.to_numpy(float)*factor
    near = b.rezultat.to_numpy(float)
    require(np.max(np.abs(values-near),initial=0.)<=EPS and
            np.array_equal(np.sign(values),np.sign(near)),'cash by key')
    require(fingerprint(a)==fingerprint(b),'keys')
    blob = np.column_stack([a.trade_id,a['rank'],b['rank']]).astype(DT).tobytes()
    moved = validate(blob,x,y)
    require(moved==info['changed_ids'],'permutation count')
    report = dict(rows=n,keys=fingerprint(a),sha256=hashlib.sha256(blob).hexdigest(),
                  bytes=len(blob),moved=moved,diagnostic=dict(info,decision=status))
    return blob,report
