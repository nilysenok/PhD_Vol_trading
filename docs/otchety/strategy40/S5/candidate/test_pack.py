import numpy as np
import pandas as pd
import pytest

from candidate.pack import (shared, project, unpack, check_rebuild, WEIGHT, limit, RAW,
                            STD, R, W, NAMES, PAPERS)


def sample():
    frame = pd.DataFrame(dict(ticker=np.repeat(PAPERS,5),bar=list(range(5))*17,
                       vremya=list(pd.date_range('2015-02-02 10:00',periods=5,freq='10min'))*17,
                       open=np.arange(85)+100.,position=[0.,1.,0.,0.,0.]*17,volume=100))
    book = frame.copy()
    book['position'] *= WEIGHT
    return frame,book


def test_limits():
    assert RAW==7150608 and R==31042 and len(NAMES)==18
    assert limit('REF118','crossings')==82*W and limit('A','opportunity')==R
    assert limit('E_A','requests')==2*R and limit('E_REF','transitions')==2*R
    assert limit('REF118','source_native')==STD and limit('B','vector')==RAW
    assert limit('E_B','best5_selected')>=round(R*2*.05)
    with pytest.raises(ValueError):
        limit('E_B','unset')


@pytest.mark.parametrize('which',['projection','swap','reverse','truncate','vectors','book','role','type'])
def test_tampering(which):
    base,book = sample()
    part = shared(base)
    vector,pin = project(part,book,'author','A')
    assert pin==check_rebuild(base,book,'author','A')
    if which=='projection':
        part.at[2,'open'] = np.nextafter(part.at[2,'open'],np.inf)
    elif which=='swap':
        part = part.iloc[::-1].reset_index(drop=True)
    elif which=='reverse':
        vector = vector.iloc[::-1].reset_index(drop=True)
    elif which=='truncate':
        vector = vector.iloc[:-1]
    elif which=='vectors':
        book.at[4,'position'] = WEIGHT
        vector,other = project(part,book,'author','B')
        assert other['vector']!=pin['vector']
    elif which=='book':
        pin['book'] = 'AD'
    elif which=='role':
        pin['role'] = 'independent'
    else:
        vector['row'] = vector.row.astype('int64')
    with pytest.raises(ValueError):
        unpack(part,vector,pin,'author','A')


def test_mixed_quote_rejected_before_save():
    base,book = sample()
    book.at[3,'open'] += .01
    with pytest.raises(AssertionError):
        project(shared(base),book,'author','A')
