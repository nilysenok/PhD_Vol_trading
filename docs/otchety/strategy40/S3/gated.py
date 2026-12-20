"""Compare entry gates, fixed serving sizes and predeclared placebos."""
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
import order_gate
from panel70 import demand,digest,o,HERE,DEST

r = series.r


def measured(n,f,g):
    modules = [importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    if hasattr(modules[0],'prepare'):
        modules[0].prepare(f,g)
    pairs = [m.plan(f,g) for m in modules]
    for i,(a,b) in enumerate(zip(*pairs)):
        demand(set(a)==set(b),'plan names')
        for k in a:
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-10)
            if not i:
                demand(np.isfinite(a[k]).all() and (a[k]>0).all() and (a[k]<=1).all(),'size bounds')
            else:
                demand(a[k].dtype==bool,'gate')
            if a[k].shape==f.close.shape:
                a[k] = np.repeat(a[k],9,axis=0)
            demand(a[k].shape==g['k'].shape,'axis')
    scales,gates = pairs[0]
    demand(set('ABC')<=set(scales)|set(gates),'three')
    return scales,gates


def market(f,books):
    dates,idx = f.m.ref['idx']
    panel = pd.Series(idx,index=pd.DatetimeIndex(dates)).reindex(f.ds)
    vec = np.log(panel/panel.shift()).to_numpy()[f.row]
    good = np.isfinite(vec)
    year = f.ds[f.row].year.to_numpy()
    top = max(set(year),key=lambda y:vec[good&(year==y)].sum())
    printout = dict(strongest=int(top),days=int(good.sum()),index=float(vec[good].sum()*100))
    for k in ('K0','K1','A','B','C'):
        line = r.it.port_series(books[k]['main'],f.row,f.m.rate)
        printout[k] = dict(vs_cash=float(line['ex'][good].sum()*100),
                           vs_index=float((line['tot']-vec)[good].sum()*100))
    return printout


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    factors,gates = measured(n,f,g)
    base = g['k']&g['right']
    labels = ['K0','K1',*sorted(set(factors)|set(gates))]
    emit('SIGNALS_AGREE',count=len(labels),grid=list(g['o'].shape))
    books,details,ref = {},{},{}
    for k in labels:
        books[k],details[k] = {},{}
        bins = dict(state=g['k'],rights=g['right'])
        model = base
        if k in gates:
            bins.update(gate=gates[k])
            model = order_gate.model(base,gates[k],g['o'])
        if k in factors:
            bins.update(amount=factors[k])
            model = money.model(model,factors[k])
        pos = {t:model[np.isfinite(g['o'][:,j]),j].astype(float) for j,t in enumerate(o.T)}
        close,nxt,q = o.evaluate(f.m,pos)
        if k in ('K0','K1'):
            pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
        books[k].update(close=close,next=nxt)
        for scenario,delays in r.DELAYS.items():
            if k not in r.stats70.NAMES and scenario!='main':
                continue
            if k in gates:
                one,two = order_gate.restrict(gates[k])
                with one,two:
                    w,x,d = r.book(f,g,g['k'],k,delays)
                demand(not ((x['orders']>0)&~gates[k]).any(),'gate bypass')
                weight = x['held']
                if scenario=='main':
                    bins['trades'] = phase.trades(g,x)
            elif k in ('K0','K1'):
                w,x,d = r.book(f,g,g['k'],k,delays)
                if k=='K1':
                    ref[scenario] = x
                if scenario=='main':
                    bins['trades'] = phase.trades(g,x)
                weight = x['held']
            if k in factors:
                if k not in gates:
                    x = ref[scenario]
                weight = money.sizes(x['orders'],x['fills'],x['held'],factors[k],delays[0])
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
        if k not in factors or k in gates:
            continue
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
    return dict(market=market(f,books),candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


if __name__=='__main__':
    with patch.object(series,'calc',calc):
        series.main(int(sys.argv[1]),sys.argv[2])
