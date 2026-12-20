"""One three-rule entry-size trial, same purchases as K1 for all scenarios."""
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


import rules92
import peer92


def features(g):
    a,b = rules92.signals(g),peer92.signals(g)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    return a


def resize(g,events,k,held,delays):
    weight,note = rules92.resize(g,events,k,held,delays)
    peer = peer92.resize(g,events,k,held,delays)
    np.testing.assert_array_equal(weight,peer)
    return weight,note


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    demand(n==92,'round')
    events = features(g)
    base = g['k']&g['right']
    emit('SIGNALS_AGREE',count=5,grid=list(g['o'].shape))
    books,details,ref = {},{},{}
    for k in ('K0','K1','A','B','C'):
        books[k],details[k] = {},{}
        bins = dict(state=g['k'],rights=g['right'])
        model = base
        if k in 'ABC':
            model,_ = resize(g,events,k,base,None)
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
                x = ref[scenario]
                weight,note = resize(g,events,k,x['held'],delays)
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
        demand(np.array_equal(w.P>0,mate.P>0),'different names')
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
