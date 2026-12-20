"""Cross-check using lags and projected prices, rank counts and explicit votes."""
import numpy as np
import pandas as pd


def signals(o, h, l, c, end):
    observed = pd.Series(c).dropna()
    raw = observed.to_numpy()
    x = np.log(raw)
    slopes = []
    for lag in range(1,27):
        diff = (x[lag:-1] - x[:-1-lag])/lag
        slopes.extend(diff[i:i+len(raw)-27] for i in range(27-lag))
    b = np.partition(np.stack(slopes, axis=1),175,axis=1)[:,175]
    above = b > 1e-12
    below = b < -1e-12
    for lag in range(1,28):
        diff = (x[27:]-x[27-lag:len(x)-lag]) - b*lag
        above &= diff > 1e-12
        below &= diff < -1e-12
    old = observed.rolling(18).median().shift(18).values[35:]
    high, low = np.zeros(len(old), int), np.zeros(len(old), int)
    for lag in range(18):
        last = raw[35-lag:len(raw)-lag]
        high += last > old
        low += last < old
    last_day = None
    intra, daily, times, buy, sell = [], [], [], [], []
    for t in np.flatnonzero(end):
        if not np.all(np.isfinite(c[t-8:t+1])):
            continue
        if last_day is not None:
            intra.append(np.sign(c[t]-o[t-8]))
            daily.append(np.sign(c[t]-last_day))
            if len(intra)>=5:
                times.append(t)
                buy.append(all(row[-5:].count(1)>=3 for row in (daily,intra)))
                sell.append(all(row[-5:].count(-1)>=3 for row in (daily,intra)))
        last_day = c[t]
    return dict(A=(observed.index.values[27:],above,below),
                B=(observed.index.values[35:],high>=14,low>=14),
                C=tuple(map(np.asarray,(times,buy,sell))))
