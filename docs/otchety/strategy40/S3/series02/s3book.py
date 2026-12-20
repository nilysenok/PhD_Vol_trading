"""Plan-specific order and size rules on the unchanged cash and queue protocol."""
import json
import sys
import importlib
from unittest.mock import patch
import s3stage as s
import money,extra
import pandas as pd
import numpy as np
from panel70 import demand,digest,o,HERE,DEST

r = s.r


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = r.grid(f)
    history = s.series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    primary,peer = [importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    a,b = (m.plan(g) for m in (primary,peer))
    demand(a.keys()==b.keys() and set('ABC')<=a.keys(),'candidates')
    for key in a:
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    base = g['k']&g['right']
    models = dict(K0=base,K1=base,**a)
    emit('SIGNALS_AGREE',count=len(models),grid=list(g['o'].shape))
    books,details = {},{}
    for k,target in models.items():
        books[k],details[k] = {},{}
        bins = dict(state=g['k'] if k in ('K0','K1') else target>0,rights=g['right'])
        if k in r.stats70.NAMES:
            pos = {t:target[np.isfinite(g['o'][:,j]),j].astype(float) for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
        for scenario,delays in r.DELAYS.items():
            if k not in r.stats70.NAMES and scenario!='main':
                continue
            if k in ('K0','K1'):
                w,x,d = s.book70(f,g,g['k'],k,delays)
                weight = x['held']
                trades,check = money.ledger(g,weight.astype(float),x)
                demand(abs(check['total_pp']-d['total_pp'])<1e-8,'control')
            else:
                x,weight = primary.execute(g,k,delays,target)
                y,v = peer.execute(g,k,delays,b[k])
                for field in ('orders','fills','held'):
                    np.testing.assert_array_equal(x[field],y[field],err_msg=k+scenario+field)
                np.testing.assert_array_equal(weight,v,err_msg=k+scenario)
                np.testing.assert_array_equal(x['fills'].cumsum(0),weight>0)
                demand((weight>=0).all() and (weight<=1).all() and not weight[:144*9].any(),'weights')
                demand(not ((x['fills']>0)&~g['right']).any() and (weight>0).sum(1).max()<=3,'seats')
                w,trades,d = money.book(f,g,weight,x)
                bins[scenario+'_weight'] = weight
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins.update(extra.decompose(f,g,dict(held=weight),w),trades=trades)
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    s.series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


def setup(stack):
    stack.enter_context(patch.object(s.series,'calc',calc))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
