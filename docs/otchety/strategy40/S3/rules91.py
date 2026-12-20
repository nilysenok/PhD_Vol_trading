import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
from panel70 import o


def size(f,g):
    out = np.ones((3,len(f.ds),17))
    for j,k in enumerate(o.T):
        b = f.m.bars['D'][k]
        x = np.diff(b.c)
        live = f.on[b.cal[:-1],j]
        steps = win(x,21)
        n = np.count_nonzero(steps,axis=1)
        v = (steps>0).sum(1)/np.where(n>0,n,1)
        a = np.where(n>0,np.clip(v/.6,.4,1),1)
        total = win(live,126).sum(1)
        bad = win(live&(b.o[1:]<b.c[:-1]),126).sum(1)
        weights = np.where((total>=12)&(bad*2>total),.5,1.)
        support = win(b.l,10).min(1)
        risk = np.where(np.log(b.c[9:]/support)>.05,.5,1.)
        record = np.ones((3,len(b.c)))
        record[0,21:] = a
        record[1,126:] = weights
        record[2,9:] = risk
        prior = np.searchsorted(b.cal,np.arange(len(f.ds)))-1
        out[:,prior>=0,j] = record[:,prior[prior>=0]]
    return dict(zip('ABC',out))
