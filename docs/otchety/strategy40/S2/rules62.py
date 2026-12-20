"""One hour from a local shock; match calendar, fills and expenses."""
from dataclasses import replace
import numpy as np
from book import Rule, shock, execute

PAIRS = list(zip('ABC','XYZ',[0.]*3))
GROUPS = []


def rules(p):
    items = {}
    for (name,ctrl,_), (first,last) in zip(PAIRS, ((19,19),(1,2),(43,43))):
        ref = p.open[:,:,first]
        c = p.close[:,:,last]
        x,s,event = shock(ref,c)
        event &= p.present[:,:,first:last+1].all(2)
        arm = Rule(ref,x,s,event,event,np.full_like(x,np.inf),c,last+1,last+7)
        items[name] = arm
        items[ctrl] = replace(arm, side=0)
    return items


def signs(n):
    return 2*np.random.default_rng(6201).integers(0,2,n)-1


def placebo(rows, sign):
    result = rows.copy()
    delta = (sign[rows['day']] - 1) * rows['gross']
    result['gross'] += delta
    result['net'] += delta
    return result


def trade(p, ruleset, cfg):
    direction = signs(len(p.days))
    books = {}
    changes = {}
    for name,ctrl,_ in PAIRS:
        b = execute(p,ruleset[name],cfg)
        books[name] = b
        books[ctrl] = placebo(b,direction)
        changes[name] = direction[:,None] == -1
    return books,changes
