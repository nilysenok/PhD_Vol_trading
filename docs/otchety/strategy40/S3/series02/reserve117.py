"""One rotation triad with per-execution eligibility and a hold-until-exit control."""
import json
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd
import s3stage as s
import extra
import phase
import series
import rules117
import peer117
from panel70 import demand,digest,o,HERE,DEST

r = series.r


def check(f,g):
    a,b = (m.plan(f,g) for m in (rules117,peer117))
    valid = a['H'].any(1)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
        demand(not (a[k]&g['right']).any() and not a[k][~valid].any(),'calendar')
        demand((a[k]|g['right']).sum(1).max()<=3 and a[k].sum(1).max()<=1,'seats')
    return a


def calc(folder,emit,n):
    demand(n==117,'round')
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    extra_right = check(f,g)
    keys = ('K0','K1','A','B','C','H')
    emit('SIGNALS_AGREE',count=6,grid=list(g['o'].shape))
    books,details = {},{}
    for k in keys:
        books[k],details[k] = {},{}
        bins = dict(original_right=g['right'],base_signal=g['k'])
        if k!='H':
            model = g['k']&(g['right']|extra_right.get(k,False))
            pos = {t:model[np.isfinite(g['o'][:,j]),j].astype(float) for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
            bins['model'] = model
        for scenario,delays in r.DELAYS.items():
            if k=='H' and scenario!='main':
                continue
            if k in ('K0','K1'):
                st,rights = g['k'],g['right']
            else:
                spare = extra_right[k]
                st,rights = g['k'],g['right']|spare
                bins['spare'] = spare
            w,x,d = r.book(f,dict(g,right=rights),st,k,delays)
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in dict(x,rights=rights,signal=st).items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins['state'] = st
                bins.update(phase.decompose(f,g,x,w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


def setup(stack):
    stack.enter_context(patch.object(series,'calc',calc))
    stack.enter_context(patch.object(r,'book',s.book70))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
