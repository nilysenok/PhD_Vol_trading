"""One morning decision across four different reference intervals."""
import numpy as np
from book import Rule, shock


def previous(x):
    return np.vstack([np.full_like(x[:1], np.nan), x[:-1]])


def rules(p):
    auction = p.close[:, :, 0]
    c1, c2 = p.close[:, :, 1], p.close[:, :, 2]
    prices = {'A': (previous(p.close[:, :, 53]), c1), 'B': (auction, c2),
              'C': (previous(p.close[:, :, 46]), previous(p.close[:, :, 52])),
              'D': (p.open[:, :, 1], c2)}
    info = {k: shock(ref, c) for k,(ref,c) in prices.items()}
    mask = np.logical_and.reduce([np.isfinite(x) & (s > 0) for x,s,_ in info.values()])
    out = {}
    for key, (ref,c) in prices.items():
        x,s,events = info[key]
        target = np.sqrt(ref*c)
        accept = c2 < target
        if key == 'C':
            accept &= auction < target
        out[key] = Rule(ref, x, s, events & mask, accept, target, c, 3)
    return out


PAIRS = [(key, 'D', 0.) for key in 'ABC']
GROUPS = [('A', 'B', 'C', 'D')]
