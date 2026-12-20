"""Preserve both diagnostic position matrices before the ledger hash, on ABC only."""
import importlib
import sys
import json
from unittest.mock import patch
import flow4
import s3stage as s
import s3rating
import phase
from panel70 import demand,o,HERE,DEST,digest
import numpy as np
import pandas as pd

r = s.r


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = r.grid(f)
    history = s.series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    rights,scores,decisions = s3rating.rank(n,f,g)
    models = dict(K0=f.seat,K1=f.seat,**rights)
    emit('SIGNALS_AGREE',count=len(models),grid=list(g['o'].shape))
    books,details = {},{}
    for k,active in models.items():
        grid = dict(g,right=np.repeat(active,9,axis=0))
        signal = grid['k']
        books[k],details[k] = {},{}
        bins = dict(state=signal,rights=grid['right'],decisions=decisions,
                    passed=f.passed[decisions-1],on=f.on[decisions-1],months=g['month'][::9])
        if k in scores:
            bins.update(ranking=scores[k][decisions])
        if k in r.stats70.NAMES:
            pos = {t:(signal[:,j]&grid['right'][:,j])[np.isfinite(grid['o'][:,j])].astype(float)
                   for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
            if k in ('A','B','C'):
                bins.update(diagnostic_close=close.P.copy(),diagnostic_next=nxt.P.copy())
        for scenario,delays in r.DELAYS.items():
            if k not in r.stats70.NAMES and scenario!='main':
                continue
            w,x,d = s.book70(f,grid,signal,k,delays)
            demand(not ((x['fills']>0)&~grid['right']).any(),'purchase outside rights')
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins.update(phase.decompose(f,grid,x,w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    s.series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)



def setup(stack):
    module.setup(stack)
    stack.enter_context(patch.object(s.series,'calc',calc))


if __name__=='__main__':
    entry = sys.argv.pop(1)
    demand(entry in ('gate4','live3','detail3','trace3'),'allowed executor')
    module = importlib.import_module(entry)
    s.main(int(sys.argv[1]),sys.argv[2],setup)
