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


def verify60(p, sig):
    from statistics import median
    for j in range(p.close.shape[1]):
        records = []
        for i in range(len(p.close)):
            a, b = p.close[i, j, 0], p.close[i, j, 2]
            x = np.log(b/a)
            if i >= p.first:
                window = [y for t,y in records[-60:] if t >= i-120]
                event = False
                if len(window) == 60:
                    mid = median(window)
                    dev = median([abs(y-mid) for y in window])
                    event = dev > 0 and x < -2 * 1.4826 * dev
                for name in 'ABCD':
                    assert sig[name+'signal'][i-p.first, j] == event
                    assert sig[name+'accept'][i-p.first, j] == event
                    assert np.isposinf(sig[name+'target'][i-p.first, j])
            if np.isfinite(x):
                records.append((i,x))


def verify_split(p, sig, b, cfg, ceiling, spec, parts, oracle):
    entry, end, mode, budget = spec
    assert budget == 'split' and mode == 'target'
    records = [oracle(p, sig, 'C', leg, cfg, ceiling//2, (entry+i, end, mode, 'past'))
               for i,leg in enumerate(parts)]
    cash, exp = [records[0][i]+records[1][i] for i in range(2)]
    mask = records[0][2] | records[1][2]
    first, second = parts
    assert np.array_equal(b['q'], first['q']+second['q'])
    assert np.array_equal(cash[b['day'], b['j']], b['net'])
    assert np.array_equal(b['fee'],first['fee']+second['fee'])
    assert np.array_equal(b['debit'],first['debit']+second['debit'])
    assert np.array_equal(b['over_in'],first['over_in']|second['over_in'])
    hit = b['q'] > 0
    raw = p.volume[b['day'][hit]+p.first, b['j'][hit], b['sell'][hit]]
    assert np.array_equal(b['over_out'][hit],b['q'][hit]*100 > raw*cfg.participation)
    return cash, exp, mask
