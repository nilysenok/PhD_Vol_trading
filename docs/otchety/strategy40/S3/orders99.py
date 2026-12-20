"""Alternative acquisition policies on the original trend decision."""
import importlib
import json
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd
import extra
import phase
import series
import money
from panel70 import demand,digest,o,HERE,DEST

r = series.r


import rules99
import peer99


def execute(g,k,events,delays,ref):
    size,prev = events
    trace = np.zeros_like(g['k'])
    x = ref
    if k=='A':
        x,trace = rules99.limit(g,prev,delays)
        peer,seen = peer99.limit(g,prev,delays)
        np.testing.assert_array_equal(trace,seen)
        for key in x:
            np.testing.assert_array_equal(x[key],peer[key])
        weight = x['held'].astype(float)
    if k=='B':
        weight = rules99.split(g,x)
        np.testing.assert_array_equal(weight,peer99.split(g,x))
    if k=='C':
        weight = money.sizes(x['orders'],x['fills'],x['held'],size,delays[0])
    np.testing.assert_array_equal(x['fills'].cumsum(0),weight>0)
    demand(((weight>0).sum(1)<=3).all() and not ((x['fills']>0)&~g['right']).any(),'orders')
    return x,weight,trace


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    demand(n==99,'round')
    events = rules99.price(g)
    other = peer99.price(g)
    np.testing.assert_allclose(events[0],other[0],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(events[0]<1,other[0]<1)
    np.testing.assert_array_equal(events[1],other[1])
    base = g['k']&g['right']
    emit('SIGNALS_AGREE',count=5,grid=list(g['o'].shape))
    books,details,ref = {},{},{}
    for k in ('K0','K1','A','B','C'):
        books[k],details[k] = {},{}
        bins = dict(state=g['k'],rights=g['right'])
        model = base
        if k in 'ABC':
            bins.update(o=g['o'],c=g['c'],scale=events[0],month=g['month'])
        pos = {t:model[np.isfinite(g['o'][:,j]),j].astype(float) for j,t in enumerate(o.T)}
        close,nxt,q = o.evaluate(f.m,pos)
        if k in ('K0','K1'):
            pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
        books[k].update(close=close,next=nxt)
        for scenario,delays in r.DELAYS.items():
            if k in ('K0','K1'):
                w,x,d = r.book(f,g,g['k'],k,delays)
                if k=='K1':
                    ref[scenario] = x
                if scenario=='main':
                    bins['trades'] = phase.trades(g,x)
                weight = x['held']
            else:
                x,weight,note = execute(g,k,events,delays,ref[scenario])
                bins[scenario+'_checks'] = note
                w,trades,d = money.book(f,g,weight,x)
                bins[scenario+'_weight'] = weight
                if scenario=='main':
                    bins['trades'] = trades
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins.update(extra.decompose(f,g,dict(held=weight),w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    for k,rec in result.items():
        w = books[k]['main']
        mate = books['K1']['main']
        if not np.array_equal(w.P>0,mate.P>0):
            continue
        diff = (w.G-w.C)-(mate.G-mate.C)
        rec['quantity_delta'] = {}
        for label in ('h1','h2'):
            mask = f.row & ((f.ds.year<2019) if label=='h1' else (f.ds.year>=2019))
            rec['fail'].remove('K1_added_less_removed_'+label)
            v = r.stats70.PP*diff[mask].sum()
            rec['quantity_delta'][label] = v
            if v<=0:
                rec['fail'].append('K1_size_'+label)
    series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


if __name__=='__main__':
    with patch.object(series,'calc',calc):
        series.main(int(sys.argv[1]),sys.argv[2])
