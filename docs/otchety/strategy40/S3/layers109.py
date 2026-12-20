"""Combine separately executed signals at a shared opening under one seat cap."""
from unittest.mock import patch
import importlib
import json
import sys
import numpy as np
import pandas as pd
import extra,phase,money,series
from panel70 import demand,digest,o,HERE,DEST

r = series.r


from pool import combine as merge


def measured(n,f,g):
    (st,slots),(other,pairs) = (importlib.import_module(prefix+str(n)).plan(f,g)
                                for prefix in ('rules','peer'))
    for k in st:
        np.testing.assert_array_equal(st[k],other[k])
    grids = {}
    for key,seats in slots.items():
        np.testing.assert_array_equal(seats,pairs[key])
        demand(seats.sum(1).max()<=3 and not seats[~f.row].any(),'seats')
        st[key] = g['k']
        if key.startswith('B'):
            week = f.ds.to_period('W-SUN').asi8
            boundary = np.r_[True,week[1:]!=week[:-1]] | (f.row&~np.r_[False,f.row[:-1]])
        else:
            boundary = np.r_[True,(seats[1:]!=seats[:-1]).any(1)]
        grids[key] = dict(g,right=np.repeat(seats,9,axis=0),
                          month=np.repeat(boundary.cumsum(),9))
    return dict(K0=g['k'],K1=g['k'],**st),{'A':('D','F')},grids


def control(f,g,signal,key,delay):
    return r.book(f,g,signal,key,delay)


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    states,blend,grids = measured(n,f,g)
    emit('SIGNALS_AGREE',count=len(states)+len(blend),grid=list(g['o'].shape))
    books,details,fills = {},{},{}
    for k in [*states,*blend]:
        books[k],details[k],fills[k] = {},{},{}
        local = grids.get(k,g)
        if k in states:
            st = states[k]
            model = (st&local['right']).astype(float)
        else:
            a,b = blend[k]
            st = states[a]|states[b]
            model = .5*(states[a].astype(float)+states[b])*g['right']
        bins = dict(state=st,rights=local['right'])
        if k in r.stats70.NAMES:
            pos = {t:model[np.isfinite(g['o'][:,j]),j] for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
        for tag,dl in r.DELAYS.items():
            if k in states:
                w,x,d = control(f,local,st,k,dl)
                fills[k][tag] = x
                weight = x['held']
                if tag=='main':
                    bins['trades'] = phase.trades(g,x)
            else:
                p,q = books[a][tag],books[b][tag]
                weight,x = merge(g,p,q,fills[a][tag],fills[b][tag])
                w,trades,d = money.book(f,g,weight,x)
                for key in ('P','G'):
                    np.testing.assert_allclose(getattr(w,key),(getattr(p,key)+getattr(q,key))*.5,
                                               rtol=0,atol=1e-12)
                demand((w.C<=(p.C+q.C)/2+1e-12).all(),'net fee')
                if tag=='main':
                    bins['trades'] = trades
                bins['pair'] = np.array([a,b])
                bins[tag+'_weight'] = weight
            books[k][tag] = w
            details[k][tag] = d
            for key,arr in x.items():
                bins[tag+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[tag+'_'+key] = getattr(w,key)
            if tag=='main':
                bins.update(extra.decompose(f,g,dict(held=weight),w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


if __name__=='__main__':
    with patch.object(series,'calc',calc):
        series.main(int(sys.argv[1]),sys.argv[2])
