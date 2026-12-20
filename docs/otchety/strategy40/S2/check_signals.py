"""Second implementation of event filters for later rounds."""
import numpy as np
import pandas as pd


def verify59(p, sig):
    c = lambda k: pd.DataFrame(p.close[:, :, k])
    sources = (c(53).shift(), c(0), c(46).shift(), pd.DataFrame(p.open[:, :, 1]))
    end = (c(1), c(2), c(52).shift(), c(2))
    common = np.ones_like(p.open[:, :, 1], dtype=bool)
    signals = {}
    for name, a, b in zip('ABCD', sources, end):
        x = np.log(b/a)
        scale = np.full(x.shape, np.nan)
        for j in x:
            raw = x[j].dropna()
            rows = raw.index.to_numpy()
            if len(rows) < 60:
                continue
            win = np.lib.stride_tricks.sliding_window_view(raw.to_numpy(), 60)
            mad = np.median(abs(win - np.median(win, axis=1, keepdims=True)), axis=1)
            latest = np.searchsorted(rows, x.index, side='left') - 1
            ok = (latest >= 59) & (rows[np.maximum(latest-59,0)] >= x.index-120)
            scale[ok, j] = mad[latest[ok]-59]*1.4826
        common &= np.isfinite(x.to_numpy()) & (scale > 0)
        signals[name] = x.to_numpy() < -2*scale
        q = np.sqrt(a*b)
        assert np.allclose(q.to_numpy()[p.first:], sig[name+'target'], equal_nan=True)
        allowed = (c(2) < q)
        if name == 'C':
            allowed &= c(0) < q
        assert np.array_equal(allowed.to_numpy()[p.first:], sig[name+'accept'])
    for k in signals:
        assert np.array_equal((signals[k] & common)[p.first:], sig[k+'signal'])
