"""One rotation triad with per-execution eligibility and a hold-until-exit control."""
import json
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd
import extra
import phase
import cycles86
import series
import rules86
import peer86
from rotation86 import schedule
from panel70 import demand, digest, o, HERE, DEST

r = series.r


def check(key,g,modules,stats,delays):
    a,b = (schedule(key,g,m,v,delays,idx==1) for idx,(m,v) in enumerate(zip(modules,stats)))
    for field,(x,y) in enumerate(zip(a,b)):
        np.testing.assert_array_equal(x,y,err_msg=f'{key} {delays} {field}')
    return a


def calc(folder,emit,n):
    demand(n==86,'round')
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    modules = (rules86,peer86)
    stats = [m.measures(g,f) for m in modules]
    for i,(x,y) in enumerate(zip(*stats)):
        np.testing.assert_allclose(x,y,atol=1.1e-10,rtol=0,err_msg=f'feature {i}')
    models = {k:check(k,g,modules,stats,None)[2] for k in 'ABC'}
    keys = ('K0','K1','A','B','C','H')
    emit('SIGNALS_AGREE',count=12,grid=list(g['o'].shape))
    books,details = {},{}
    for k in keys:
        books[k],details[k] = {},{}
        bins = dict(original_right=g['right'],base_signal=g['k'])
        if k!='H':
            model = models[k] if k in models else (g['k']&g['right'])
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
                st,rights,fills,ext,source,denied,count = check(k,g,modules,stats,delays)
                for name,val in dict(extension=ext,source=source,denied=denied,pairs=count).items():
                    bins[scenario+'_'+name] = val
            w,x,d = r.book(f,dict(g,right=rights),st,k,delays)
            if k not in ('K0','K1'):
                np.testing.assert_array_equal(x['fills'],fills)
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in dict(x,rights=rights,signal=st).items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins['state'] = st
                bins.update(phase.decompose(f,g,x,w))
                if k in ("A","B","C"):
                    bins.update(cycles86.alternative(g,x,source,bins["trades"],k))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    for k in 'ABC':
        for suffix,base in [('0','K1'),('1','H')]:
            key = k+suffix
            details[key] = {'main':details[base]['main']}
            file = folder/(key+'.npz')
            with np.load(folder/(base+'.npz')) as z:
                np.savez_compressed(file,**{s:z[s] for s in z.files if not s.startswith(('entry_','exit_','both_'))})
            emit('PAIR_AGREES',name=key,output=digest(file))
    result = r.stats70.summarize(f,books)
    series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


if __name__=='__main__':
    with patch.object(series,'calc',calc):
        series.main(86,sys.argv[1])
