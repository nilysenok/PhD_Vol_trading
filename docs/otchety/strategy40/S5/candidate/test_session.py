from datetime import date
import numpy as np
import pandas as pd
import pytest

from candidate.path import positions,clock
from candidate.projection import build
from candidate.session import collect
from capital05_panel import panel
from r05_adapter import assemble, PAPERS
from peer05_engine import BOOKS


@pytest.fixture(scope='module')
def pair():
    frames = assemble(panel())
    return frames[0],[build(frames,r) for r in ('author','independent')]


@pytest.mark.parametrize('lag',[2,3])
def test_collection(pair,lag):
    market,(a,b) = pair
    planned = list(pd.bdate_range('2015-01-02','2015-01-09').date)
    left,lframes,lstats = collect(a,lag,planned)
    right,rframes,rstats = collect(b,lag,planned)
    assert left==right and lstats==rstats
    assert len(lframes)==8 and all(x['bars']==162 for x in lstats.values())
    for name in lframes:
        pd.testing.assert_frame_equal(lframes[name],rframes[name],check_exact=True)
    c = lframes['C']
    assert len(c)==len(planned)*17
    assert c.structural.sum()==9
    assert (c.loc[c.structural,'depth']==-1).all()
    assert c[c.rule=='ELIGIBLE'].shape[0]==8
    assert (c.loc[c.date=='2015-01-08','own_full']).all()
    assert not c.loc[c.date=='2015-01-09','own_full'].any()
    assert not c.diff_target.any() and not c.diff_signal.any()
    opens = clock(market)
    dates = {p:[date(2015,1,6)] for p in PAPERS}
    for book in BOOKS:
        pos,log = positions(market,'author',book,left,dates,opens)
        other,trail = positions(market,'independent',book,right,dates,opens)
        pd.testing.assert_frame_equal(log,trail,check_exact=True)
        for t in PAPERS:
            np.testing.assert_array_equal(pos[t],other[t])
        if book=='E_REF':
            assert len(log)==17 and log.night.all()
        if book=='E_C':
            assert len(log)==25


def test_repeated_dates(pair):
    _,(a,_) = pair
    with pytest.raises(ValueError):
        collect(a,2,[date(2016,1,5)]*2)
