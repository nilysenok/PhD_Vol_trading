"""One-bar updates of completed tests, rebounds and runs above a fixed support."""
import numpy as np


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ABCH'}
    for j in range(g['k'].shape[1]):
        active = False
        state = dict.fromkeys(out,False)
        for t,x in enumerate(g['c'][:,j]):
            if not g['right'][t,j]:
                state = dict.fromkeys(out,False)
                active = False
                continue
            if np.isfinite(x):
                top = g['h'][t,j]
                if g['k'][t,j]:
                    if not active:
                        state = dict.fromkeys(out,True)
                        active = True
                        anchor = best = x
                        low = False
                        hits = age = prior = 0
                    else:
                        best = max(best,x)
                        if x>anchor:
                            low = False
                            hits = 0
                            age += 1
                        else:
                            if age:
                                if age<prior:
                                    state['C'] = False
                                prior = age
                                age = 0
                            if low and last_high<anchor<=top:
                                hits += 1
                                if hits==2:
                                    state['A'] = False
                            if x<anchor:
                                low = True
                                state['H'] = False
                elif state['B']:
                    state['A'] = state['C'] = state['H'] = False
                    if active:
                        rising = False
                        last_peak = None
                        active = False
                    elif x>=best:
                        rising = False
                        last_peak = None
                    elif x>last:
                        rising = True
                    elif x<last and rising:
                        if last_peak is not None and last<last_peak:
                            state['B'] = False
                        last_peak = last
                        rising = False
                last = x
                last_high = top
            for key,flag in state.items():
                out[key][t,j] = flag
    return out
