"""Turnover is measured through the last completed bar."""
import numpy as np
from series04.test_holds import Scenario,example


def test_low_turnover_and_new_activity_exclude_the_future(monkeypatch):
    from . import rules323
    p,x=example()
    monkeypatch.setattr(rules323,'fall',lambda *args:x)
    p.close[120,0,48]=99.9
    p.close[120,0,50]=99.
    p.volume[120,0,49:51]=1000.
    for later in (0.,1.e10):
        p.volume[120,0,51:]=later
        raw,t=rules323.filters(p)
        assert raw[120,0] and t['A'][120,0] and t['B'][120,0] and not t['C'][120,0]
        assert p.level[120,0]==2 and not p.control[120,0]
    p.volume[115:120,0,49:51]=100.
    p.volume[120,0,50]=250000.
    _,t=rules323.filters(p)
    assert t['C'][120,0] and not t['A'][120,0] and not p.control[120,0]
