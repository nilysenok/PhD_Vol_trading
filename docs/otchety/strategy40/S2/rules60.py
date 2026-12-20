"""One cohort, two forecast budgets and two equal, separately capped child orders."""
from dataclasses import replace
import numpy as np

from book import Rule, shock, execute, matrices
from k12dev import M

PAIRS = [(key, 'D', 0.) for key in 'ABC']
GROUPS = [('A', 'B', 'C', 'D')]


def rules(p):
    ref, c = p.close[:, :, 0], p.close[:, :, 2]
    x, s, event = shock(ref, c)
    a = Rule(ref, x, s, event, event, np.full_like(c, np.inf), c, 3)
    return dict(A=a, B=replace(a, budget='current'), C=replace(a, budget='split'),
                D=replace(a, budget='unlimited'))


def combine(p, first, second, cfg):
    assert np.array_equal(first['day'], second['day']) and np.array_equal(first['j'], second['j'])
    b = first.copy()
    l = first['q'] > 0
    r = second['q'] > 0
    assert (first['sell'][l&r] == second['sell'][l&r]).all()
    b[~l] = second[~l]
    for key in ('limit','q','debit','credit','gross','fee','net'):
        b[key] = first[key] + second[key]
    b['status'][l&r] = 'both'
    b['status'][l&~r] = 'first'
    b['status'][~l&r] = 'second'
    b['status'][~l&~r] = 'neither'
    b['over_in'] = first['over_in'] | second['over_in']
    out = p.volume[b['day']+p.first, b['j'], b['sell']]
    b['over_out'] = b['q']*100 > out * cfg.participation
    return b


def trade(p, ruleset, cfg):
    initial = np.full((len(p.days), M), cfg.reserve)
    funds = initial.copy()
    for _ in range(len(p.days)+1):
        books = {k: execute(p, r, cfg, funds) for k,r in ruleset.items() if k != 'C'}
        first = replace(ruleset['C'], budget='past')
        legs = [execute(p, leg, cfg, funds//2) for leg in (first, replace(first,entry=first.entry+1))]
        books['C'] = combine(p, *legs, cfg)
        new = initial.copy()
        for b in books.values():
            new[1:] = np.minimum(new[1:], cfg.reserve + matrices(p,b,cfg)['net'].cumsum(0)[:-1])
        if np.array_equal(new, funds):
            return books, legs
        funds = new
    raise RuntimeError('no causal convergence')
