"""Synthetic coverage, normalization, timing of omitted months, unchanged transactions."""
from diagnostics269 import contrast,np


def book():
    m = np.r_[np.full(144,539),np.repeat(np.arange(540,624),21),623]
    f = np.zeros((len(m),17))
    return dict(months=m,main_P=np.ones_like(f),main_C=f.copy(),main_G=f.copy(),
                rights=f.copy(),main_fills=f.copy(),main_orders=f.copy())


def test_scaling():
    b,c = book(),book()
    b['main_P'] *= .5
    b['main_G'] += .001
    c['main_G'] += .0015
    v = contrast(b,c)
    assert v['ok'] and not v['win']
    assert v['net1']<0<v['eq1'] and v['net2']<0<v['eq2']
    assert v['tc2']==17 and v['mc1']==48 and v['minus1']==48


def test_same_money():
    b,c = book(),book()
    b['rights'][145,3] = 1
    v = contrast(b,c)
    assert not v['ok'] and not v['win'] and v['rights']==1 and v['main_fills']==0
    assert v['mc1']==v['mc2']==0


def test_calendar():
    b,c = book(),book()
    b['main_G'][np.isin(b['months'],[561,620]),0] = 1
    v = contrast(b,c)
    assert v['win'] and not v['ok']
    assert v['without1']==v['without2']==0 and v['plus1']==v['plus2']==1
