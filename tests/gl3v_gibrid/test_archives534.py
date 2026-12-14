import pandas as pd
from models_v2.gl3v.gibrid import krug534_536 as m


def test_calendar_audit_uses_each_key_once():
    contrasts = pd.read_csv(m.ROOT/'deep_534/CALENDAR.csv')
    assert len(contrasts)==36 and not contrasts.duplicated(['period','h','k']).any()
    assert contrasts.loc[contrasts.period=='T2019','changed'].eq(0).all()
    assert contrasts.loc[contrasts.period=='T2019','maximum'].eq(0).all()
    assert contrasts.loc[contrasts.period=='full','first'].eq('2022-03-24').all()


def test_frequency_and_severity_diagnostics():
    a = pd.read_csv(m.ROOT/'early_536/events.csv')
    b = pd.read_csv(m.ROOT/'early_533/events.csv')
    assert len(a)==18 and not a.duplicated(['branch','h','k']).any()
    keys = ['branch','h']
    fields = ['n','known','events','brier0']
    for k in (5,22,63):
        pd.testing.assert_frame_equal(a[a.k==k].set_index(keys)[fields],b.set_index(keys)[fields])
    for stat,j in [('brier',63),('mae',22)]:
        w = a.pivot(index=keys,columns='k',values=stat)
        pd.testing.assert_series_equal(w[5],w[j],check_names=False)
    assert (a.sync<=a.events).all() and (a.events<=a.known).all()
    assert a['false'].le(a.alerts).all()


def test_main_and_reserve_counts():
    reserve = pd.read_csv(m.ROOT/'g006/reserve/r7/out/registry.csv')
    assert reserve.attempt.sum()==88 and reserve['repeat'].sum()==4
    assert reserve.full.sum()==reserve.test2019.sum()==0
    assert reserve['shift'].sum()==64
    for i in [534,535,536]:
        assert len(pd.read_csv(m.ROOT/f'krug_{i}/POPYTKI_k{i}.csv'))==36
        assert len(pd.read_csv(m.ROOT/f'krug_{i}/OTKRYTIYA_k{i}.csv'))==18
