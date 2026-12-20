"""Entry-only restrictions expire without forcing already executed positions out."""
import sys
import numpy as np
from unittest.mock import patch
import author70
import peer70
import phase
import rules84
import peer84
import series
import extra
from panel70 import demand

gate = {}
original = series.r.book


class CheckEntry(author70._Queue):
    def close(self,idx,valid,state,right,entry,exit_,orders):
        effective = state & (self.held | gate['active'][idx])
        super().close(idx,valid,effective,right,entry,exit_,orders)


class RestrictEntry(peer70.PositionQueue):
    def observe_close(self,time,overnight):
        super().observe_close(time,overnight)
        restricted = ~gate['active'][time] & ~self.position
        self.buy_at[restricted] = -1
        self.orders[time,restricted] = 0


def signals(g,n):
    demand(n==84,'number')
    out = {'K0':g['k'],'K1':g['k']}
    for key in 'ABC':
        gate[key] = np.zeros_like(g['k'])
    for j in range(17):
        t = np.flatnonzero(np.isfinite(g['c'][:,j]))
        params = [g[p][t,j] for p in ('l','c','k','right')]
        a,b = (m.signals(*params) for m in (rules84,peer84))
        for key in 'ABC':
            np.testing.assert_array_equal(a[key],b[key])
            gate[key][t,j] = a[key]
    for key in 'ABC':
        out[key+'0'] = g['k']
        out[key+'1'] = gate[key]
        live = g['k'] & g['right']
        observed = np.isfinite(g['o'])
        permission = gate[key].copy()
        idx = np.maximum.accumulate(np.where(observed,np.arange(len(live))[:,None],-1),axis=0)
        permission = (idx>=0)&permission[idx,np.arange(17)]
        gate[key] = out[key+'1'] = permission
        if key=='B':
            out[key] = permission
        else:
            model = np.zeros_like(live)
            for i in range(len(model)):
                model[i] = live[i] & (model[i-1]|permission[i])
            out[key] = model
    return out


def book(f,g,signal,key,delays):
    if key in ('A','C'):
        gate['active'] = gate[key]
        with patch.object(author70,'_Queue',CheckEntry),patch.object(peer70,'PositionQueue',RestrictEntry):
            return original(f,g,g['k'],key,delays)
    return original(f,g,signal,key,delays)


if __name__=='__main__':
    with patch.object(series.r,'grid',extra.grid),patch.object(series,'signals',signals), \
         patch.object(series.r,'book',book),patch.object(series,'decompose',phase.decompose):
        series.main(84,sys.argv[1])
