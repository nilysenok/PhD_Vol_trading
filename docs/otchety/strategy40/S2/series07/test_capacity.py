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


def test_full_term_comparison_uses_saved_order_amounts(monkeypatch):
    from . import verify_late
    from .verify_capacity import term_setup
    from .rules324 import execute,detail
    from .evening import create
    from .at_open import mixed
    p,x=example()
    p.split=1
    p.execute=execute
    p.open[121,0,8]=101.
    p.open[124,0,8]=103.
    rules=create(p,dict.fromkeys('ABCUX',x),51)
    cfg=Scenario()
    b=mixed(p,rules,cfg,[tuple('ABCUX')])
    v=detail(p,b,{},cfg)
    for k in 'ABC':
        v[k].update(equal=v[k]['profit'],paired=[1,0])
    def bind(panel,*args):
        panel.prove_pairs=lambda *args:None
        return {}
    monkeypatch.setattr(verify_late,'bind',bind)
    term_setup(p,x,{},None)
    p.prove_pairs(b,v,cfg)


def test_calendar_decision_ignores_future_rates_and_unannounced_closures():
    from .rules325 import decisions
    import pandas as pd
    days=pd.bdate_range('2020-01-02','2020-03-10')
    d=days.get_loc('2020-02-28')
    rf=np.full(len(days),.06/365)
    rf[d-5:d]*=2
    a,b,c=decisions(days,rf)
    assert a[d] and not b[d] and c[d] and not b[d-3] and b[d-4]
    rf[d:]=0.
    short=days.delete(d+1)
    assert all(np.array_equal(before[:d+1],after[:d+1]) for before,after in
               zip((a,b,c),decisions(short,rf[:-1])))
