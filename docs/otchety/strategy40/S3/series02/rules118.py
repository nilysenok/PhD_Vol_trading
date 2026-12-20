"""Maintain one peak per active segment and a frozen retracement after the next breakout."""
import numpy as np


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ABCH'}
    market = np.repeat(np.where(g['aligned'],g['lag_index'],np.nan),9)
    for j in range(g['k'].shape[1]):
        active = False
        peak = last = None
        values = []
        signal = dict.fromkeys(out,False)
        for i in range(len(market)):
            if not g['right'][i,j]:
                active = False
                peak = last = None
                values = []
                signal = dict.fromkeys(out,False)
                continue
            c = g['c'][i,j]
            if np.isfinite(c):
                values.append((c,market[i]))
                t = len(values)-1
                if not g['k'][i,j]:
                    active = False
                    signal = dict.fromkeys(out,False)
                elif not active:
                    active = True
                    if peak is None:
                        signal = dict.fromkeys(out,True)
                    else:
                        p = peak
                        low = min(range(p,t+1),key=lambda u:values[u][0])
                        draw = np.log(values[p][0]/values[low][0])
                        signal['A'] = last is None or 0<draw<last
                        last = draw
                    peak = t
                if active and last is not None and not signal['H'] and c>=values[p][0]:
                    signal['H'] = True
                    restore = next(u for u in range(low,t+1) if values[u][0]>=values[p][0])
                    signal['B'] = last>0 and restore-low<low-p
                    known = all(np.isfinite(values[u][1]) for u in range(p,t+1))
                    signal['C'] = known and last>0 and any(
                        values[u][0]/values[u][1]>=values[p][0]/values[p][1] for u in range(low,restore))
                if active and c>=values[peak][0]:
                    peak = t
            for key in out:
                out[key][i,j] = signal[key]
    return out
