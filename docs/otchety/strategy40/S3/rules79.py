import numpy as np


def score(close,on):
    p = np.log(close)
    slopes = []
    time = np.arange(22)-10.5
    for i in range(0,126,21):
        slopes.append(np.sum(p[i:i+22]*time)/np.sum(time**2))
    return sorted(slopes)[1],np.mean(np.diff(close[::7])>0) if on else 0.,min(p[-1]-p[-22],p[-1]-p[0])
