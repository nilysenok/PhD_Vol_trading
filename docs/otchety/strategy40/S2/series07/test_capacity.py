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


def test_late_exit_does_not_move_the_next_signal_or_forget_skipped_slots():
    from .rules324 import execute,recover
    from .evening import create
    from .at_open import mixed
    for morning in (99.,100.,np.nan):
        p,x=example()
        p.execute=execute
        x[122,0]=x[125,0]=True
        p.close[121,0,1]=morning
        p.open[121,0,8:52]=np.nan
        p.present[121,0,8:52]=False
        p.close[120,0,50]=99.9
        rules=create(p,dict.fromkeys('ABCU',x),51)
        b=mixed(p,rules,Scenario(),[tuple('ABCU')])
        assert b['A']['day'].tolist()==[0,5] and recover(b['A'])==[1,1]
        assert b['A'][0]['sell']==106 and b['C'][0]['sell']==224
        assert b['B'][0]['sell']==(116 if morning<100 else 106)
