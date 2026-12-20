import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
from panel70 import o


def plan(f,g):
    dims = g['k'].shape
    a = np.ones(dims,bool)
    b = np.zeros(dims,bool)
    scale = np.ones(dims)
    for j,name in enumerate(o.T):
        daily = np.arange(dims[0]//9)
        for h in range(9):
            goal = [2,3,4,5,6,7,8,0,0][h]
            time = daily*9+goal
            src = time[np.isfinite(g['c'][time,j])]
            value = (g['raw'][src,j]*g['c'][src,j])/(5000 if name=='VTBR' else 1)
            spread = np.log(g['h'][src,j]/g['l'][src,j])
            i = np.searchsorted(src//9,daily,side='left')-20
            obs = daily[i>=0]*9+h
            money = np.median(win(value,20),axis=1)[i[i>=0]]
            a[obs,j] = money>=10*1e6
            scale[obs,j] = np.minimum(1,.02*money/1e6)
            b[obs,j] = np.median(win(spread,20),axis=1)[i[i>=0]]>.008
        begin = None
        for t in range(dims[0]):
            if not (g['k'][t,j] and g['right'][t,j]):
                begin = None
                b[t,j] = False
            elif not np.isfinite(g['o'][t,j]):
                b[t,j] = False
            else:
                if begin is None:
                    begin = t
                b[t,j] = not b[t,j] and t<begin+9
    return {'C':scale},{'A':a,'B':b}
