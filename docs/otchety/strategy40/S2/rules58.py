"""58v2. Replace the overnight gap with a move internal to the first bar."""
from dataclasses import replace

import numpy as np

from book import Rule, shock


def rules(p):
    ref = p.open[:, :, 1]
    c, follow = p.close[:, :, 1], p.close[:, :, 2]
    x, s, event = shock(ref, c)
    target = np.sqrt(ref * c)
    a = Rule(ref, x, s, event, event, target, c, 2)
    delayed = replace(a, entry=3, accept=follow < target)
    return {'A': a, 'T': replace(a, exit='touch'),
            'B': replace(delayed, accept=delayed.accept & (follow > c)),
            'D': delayed, 'C': replace(a, exit='pressure')}


PAIRS = [('A', 'T', .10), ('B', 'D', 0.), ('C', 'A', 0.)]

GROUPS = [('A', 'T', 'C'), ('B', 'D')]
