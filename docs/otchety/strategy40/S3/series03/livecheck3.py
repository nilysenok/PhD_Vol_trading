"""Generate bounded synthetic observations and independently replay all queues."""
import numpy as np
from nightcheck import sample
from live3 import compare,dated148,author70,peer70
import importlib


def market():
    d = sample()
    d['hour_k'] = d['k'].repeat(9,axis=0).reshape(d['hour_c'].shape)
    d['hour_div'] = np.zeros_like(d['hour_c'])
    miss = ~np.isfinite(d['hour_c']+d['hour_o'])
    d['hour_c'][miss] = d['hour_o'][miss] = np.nan
    flat = d['hour_k'].reshape(-1,17)
    for t,bad in enumerate(miss.reshape(-1,17)):
        flat[t,bad] = flat[t-1,bad] if t else False
    return d


def data(d):
    return {k:d['hour_'+k].reshape(-1,17) for k in ('o','c','k','div')}


def check(n,d,keys='ABCDEF',cuts=(12,28,63,139)):
    g = data(d)
    rights,events = dated148.schedule(148,d)
    core = rights['C'],events['C']
    live = importlib.import_module('rules'+str(n)).LIVE
    for key in keys:
        for lag in ((1,1),(2,1),(1,2),(2,2)) if key in live else ((1,1),):
            result = compare(n,d,g,core,key,lag)
            if key in live:
                book = result['team'].repeat(9,axis=0)
                for mod in (author70,peer70):
                    ref = mod.execute(g['o'],g['k'],book,dated148.clock(book),*lag)
                    for k,v in ref.items():
                        np.testing.assert_array_equal(result[k],v)
            for i in cuts:
                clip = {k:v[:i+1].copy() for k,v in d.items()}
                for k in ('hh','c','hour_c','hour_o'):
                    clip[k][i] = np.nan
                for k in ('passed','fresh','k','hour_div'):
                    clip[k][i] = 0
                clip['hour_k'][i] = clip['hour_k'][i-1,8]
                cut = tuple(v[:i+1] for v in core)
                other = compare(n,clip,data(clip),cut,key,lag)
                for k in ('team','event','reasons'):
                    np.testing.assert_array_equal(result[k][:i+1],other[k])
