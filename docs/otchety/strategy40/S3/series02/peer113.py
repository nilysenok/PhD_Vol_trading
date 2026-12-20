"""Observation alignment by activation boundaries and independent order tape replay."""
from unittest.mock import patch
import numpy as np
import pandas as pd
import s3hold as hold
import peer70


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ACHD'}
    out['B'] = np.zeros(g['k'].shape)
    for j in range(g['k'].shape[1]):
        t = np.where(np.isfinite(g['o'][:,j]))[0]
        c,h,l = [g[name][t,j] for name in 'chl']
        k = g['k'][t,j]
        r = g['right'][t,j]
        top = pd.Series(h).shift().rolling(90).max()
        bottom = pd.Series(l).shift().rolling(90).min()
        slow = (np.maximum.accumulate((c>top).to_numpy()*(np.arange(len(c))+1)) >
                np.maximum.accumulate((c<bottom).to_numpy()*(np.arange(len(c))+1)))
        out['H'][t,j] = slow & r
        starts = np.where(k&~np.r_[False,k[:-1]])[0]
        ends = np.where(k&~np.r_[k[1:],False])[0]+1
        for q,(start,end,stop) in enumerate(zip(starts,ends,np.r_[starts[1:],len(k)])):
            out['A'][t[start:end],j] = out['C'][t[start:end],j] = r[start:end]
            if end==stop:
                continue
            ext = t[end:stop]
            ok = np.logical_and.accumulate(g['right'][t[end-1]:ext[-1]+1,j])[ext-t[end-1]]
            if q>0 and c[start]>c[starts[q-1]]:
                floor = min(l[start],l[starts[q-1]])
                out['A'][ext,j] = ok & np.logical_and.accumulate(c[end:stop]>=floor)
            cut = np.flatnonzero(~g['right'][:t[end-1]+1,j])
            b = max(start,np.searchsorted(t,cut[-1]+1) if len(cut) else start)
            out['C'][ext,j] = ok & np.logical_and.accumulate(slow[b:stop])[end-b:]
        marker = 0.
        shares = 0.
        for i in np.flatnonzero(np.isfinite(g['o'][:,j])|~g['right'][:,j]):
            if not g['right'][i,j]:
                marker = shares = 0.
            elif not g['k'][i,j]:
                if shares:
                    marker = g['c'][i,j]
                    shares = 0.
            elif not shares:
                if marker==0:
                    shares = 1.
                elif g['c'][i,j]>marker*np.exp(.001):
                    shares = .5
            out['B'][i,j] = shares
    out['D'] = out['B']>0
    return out


def execute(g,key,delays,target):
    class Replay(peer70.PositionQueue):
        def observe_close(self,time,overnight):
            super().observe_close(time,overnight)
            limit = time+1 if overnight else time+2
            for j in np.where(self.orders[time]>0)[0]:
                previous = np.where(self.fills[:limit,j]<0)[0]
                if not len(previous) or not self.right[previous[-1]:limit,j].all():
                    continue
                if g['c'][time,j]<=self.open[previous[-1],j]*np.exp(.001):
                    self.orders[time,j] = 0
                    self.buy_at[j] = -1
    if key in 'BD':
        live = g['k']
        ctx = patch.object(peer70,'PositionQueue',Replay)
    else:
        frame = pd.DataFrame(target.astype(float)).where(np.isfinite(g['o']))
        live = frame.ffill().fillna(0.).to_numpy(bool)
        ctx = hold.queues(g)[1] if key in 'AC' else patch.object(peer70,'PositionQueue',peer70.PositionQueue)
    with ctx:
        x = peer70.execute(g['o'],live,g['right'],g['month'],*delays)
    weight = x['held'].astype(float)
    if key=='B':
        for j in range(weight.shape[1]):
            starts = np.where(x['fills'][:,j]>0)[0]
            stops = np.r_[np.where(x['fills'][:,j]<0)[0],len(weight)]
            for idx,start in enumerate(starts):
                if idx and g['right'][stops[idx-1]:start+1,j].all():
                    weight[start:stops[idx],j] = .5
    return x,weight
