from fractions import Fraction as Q
from itertools import product

import pytest

import audit_triple04 as t


def test_junction():
    grid = {(n,y,k):Q(0) for n,y,k in product(('B','E'), t.YEARS, t.NAMES)}
    fee = {(n,y):Q(0) for n,y in product(('B','E'), t.YEARS)}
    for y,k in product(t.YEARS,t.NAMES):
        grid['B',y,k] = Q(-1,17)
        fee['B',y] = Q(3,2)
    grid['B','2021','MTLR'] -= 4
    r = t.cross(grid,fee,'E','B',t.PARTS['R2'])
    assert (r['negative'],r['negative_deletions'],r['positive_gross']) == (3,51,2)
    assert Q(r['net']) == -7 and Q(r['gross']) == Q(-5,2)
    assert Q(r['best_drop'][2]) == Q(-32,17)


def test_same_reference(monkeypatch):
    def make(folder,pin,unit,ref,count):
        labels = (ref,*t.BOOKS)
        grid = {k:Q(0) for k in product(labels,t.YEARS,t.NAMES)}
        fee = {k:Q(0) for k in product(labels,t.YEARS)}
        if folder.name=='study06':
            grid[ref,'2018','SBER'] = Q(1)
        return grid,fee
    monkeypatch.setattr(t,'prepare',make)
    with pytest.raises((AssertionError,ValueError,RuntimeError),match='reference drift'):
        t.audit(lambda *a,**k:None)
