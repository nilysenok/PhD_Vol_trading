"""Synthetic directed-halves tests, with no external reads."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import halves562 as h


def bars(returns,date='2016-01-11'):
    stamp=pd.Timestamp(date)+pd.to_timedelta(600+10*np.arange(len(returns)+1),unit='m')
    return pd.DataFrame(dict(timestamp=stamp,close=np.exp(np.r_[0.,np.cumsum(returns)])))


def raw(names,dates=('2016-01-11',)):
    return pd.MultiIndex.from_product([names,pd.to_datetime(dates)],names=['ticker','date']).to_frame(index=False)


def test_direction_and_controls():
    x=raw(['A','B','C']);mapping={'A':bars([0,0,.1,.1]),'B':bars([.1,.1,0,0]),'C':bars([.2,.2,0,0])}
    y=h.features(x,mapping).iloc[0]
    np.testing.assert_allclose(y,[2/16,1,1,0,1,1,0,0,0,1,1,1],atol=1.e-14)
    reversed={k:bars(([.1,.1,0,0] if k=='A' else [0,0,.1,.1])) for k in mapping}
    z=h.features(x,reversed).iloc[0]
    assert z[h.X]==pytest.approx(-1) and z.symmetric_cross==pytest.approx(1)
    assert list(h.features(x,mapping).columns)==h.W+[h.X,h.OK]


def test_odd_middle_is_removed_and_zero_energy():
    x=raw(['A','B','C'])
    first={'A':bars([0,0,1.,.1,.1]),'B':bars([.1,.1,-.8,0,0]),'C':bars([.1,.1,.9,0,0])}
    second={'A':bars([0,0,-1.,.1,.1]),'B':bars([.1,.1,.7,0,0]),'C':bars([.1,.1,-.9,0,0])}
    np.testing.assert_allclose(h.features(x,first),h.features(x,second),atol=1.e-14,rtol=1.e-14)
    assert h.features(x,first).iloc[0][h.X]==pytest.approx(1)
    zero={t:bars([0]*4) for t in ['A','B','C']};z=h.features(x,zero)
    assert z[h.OK].eq(1).all()
    assert z[h.W[3:]+[h.X]].eq(0).all().all()


def test_missing_prices_change_coverage_without_compression():
    x=raw(['A','B','C']);mapping={t:bars([.1]*8) for t in ['A','B','C']}
    mapping['B']=mapping['B'].drop(index=2).reset_index(drop=True)
    mapping['C']=mapping['C'].drop(index=6).reset_index(drop=True)
    y=h.features(x,mapping).iloc[0]
    assert y[h.OK]==1 and y.early_coverage==.75 and y.late_coverage==.75 and y.halves_donors==2/16
    sparse={t:bars([.1]*4) for t in ['A','B','C']}
    sparse['B']=sparse['B'].drop(index=1).reset_index(drop=True)
    assert h.features(x,sparse).iloc[0].eq(0).all()


def test_exact_intervals_and_no_overnight_pair():
    x=raw(['A','B','C']);mapping={t:bars([.1]*4) for t in ['A','B','C']}
    mapping['B']['timestamp']+=pd.Timedelta(minutes=1)
    assert h.features(x,mapping).iloc[0].eq(0).all()
    b=bars([.1]*4)
    previous=pd.DataFrame(dict(timestamp=[pd.Timestamp('2016-01-08 18:20')],close=[.1]))
    with_gap={t:pd.concat([previous,b],ignore_index=True) for t in ['A','B','C']}
    np.testing.assert_array_equal(h.features(x,with_gap),h.features(x,{t:b for t in ['A','B','C']}))


def test_irAO_exclusion_and_self_not_in_peer_mean():
    date=str(h.BREAK.date());names=['A','B','C','IRAO'];x=raw(names,[date])
    mapping={t:bars([.1,.1,0,0],date) for t in names};mapping['A']=bars([0,0,.1,.1],date)
    y=h.features(x,mapping)
    assert y.iloc[0].halves_donors==2/16 and y.iloc[-1].eq(0).all()
    mapping['IRAO']=bars([-1]*4,date)
    np.testing.assert_array_equal(y,h.features(x,mapping))
    before=y.iloc[0][['peer_early','peer_late']]
    mapping['A']=bars([-.1,-.1,-.1,-.1],date)
    np.testing.assert_allclose(before,h.features(x,mapping).iloc[0][['peer_early','peer_late']])


def test_future_mutation_and_physical_prefix_exact():
    names=['A','B','C'];dates=['2016-01-11','2016-01-12','2016-01-13'];x=raw(names,dates)
    mapping={t:pd.concat([bars(([.1,-.1,.2,-.2] if t=='A' else [.2,.1,-.1,-.2]),d) for d in dates],ignore_index=True) for t in names}
    original=x.join(h.features(x,mapping)).set_index(['ticker','date'])
    cut=pd.Timestamp('2016-01-12');short=x[x.date.lt(cut)].reset_index(drop=True)
    truncated={t:b[b.timestamp.lt(cut)].reset_index(drop=True) for t,b in mapping.items()}
    actual=short.join(h.features(short,truncated)).set_index(['ticker','date'])
    pd.testing.assert_frame_equal(original.loc[actual.index],actual,check_exact=True)
    changed={t:b.copy() for t,b in mapping.items()}
    for b in changed.values():b.loc[b.timestamp.ge(cut),'close']*=1000
    pd.testing.assert_frame_equal(x.join(h.features(x,changed)).set_index(['ticker','date']).loc[actual.index],actual,check_exact=True)


def test_invalid_inputs_and_short_halves():
    x=raw(['A','B','C']);mapping={t:bars([.1]*3) for t in ['A','B','C']}
    assert h.features(x,mapping).eq(0).all().all()
    bad=mapping.copy();bad['A']=bad['A'].copy();bad['A'].loc[1,'timestamp']=bad['A'].timestamp.iloc[0]
    with pytest.raises(ValueError):h.features(x,bad)
    with pytest.raises(ValueError):h.features(x.set_axis([2,4,6]),mapping)
    with pytest.raises(ValueError):h.features(pd.concat([x,x],ignore_index=True),mapping)
