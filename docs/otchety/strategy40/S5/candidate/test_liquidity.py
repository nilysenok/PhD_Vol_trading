from fractions import Fraction as Q
import hashlib

import pandas as pd
import pytest

from candidate.liquidity import rows,audit


def sample():
    return pd.DataFrame(dict(ticker=['AFLT','AFLT','IRAO'],
        vhod=pd.to_datetime(['2018-12-27 12:00','2018-12-28 12:00','2018-12-27 12:00']),
        vyhod=pd.to_datetime(['2018-12-27 12:10','2018-12-28 12:10','2018-12-27 12:10']),
        cena_vhoda=[100.,100.,99.],cena_vyhoda=[100.,120.,108.]))


def test_separate_cash():
    t = sample()
    f = rows(t.iloc[::-1])
    assert f.buy.tolist()==[True,False,True]
    assert f.deficit.iat[1]==float(Q(2,2001)) and audit(t,f)['underfunded']==1
    assert f['sequence'].tolist()==[1,2,1]


@pytest.mark.parametrize('start',[Q(0),Q(1)-Q(1,10**40),Q(1)-Q(1,10**510)])
def test_display_not_decisive(start):
    t = sample()
    f = rows(t,start)
    assert not f.buy.any() and f.short.all()
    if start:
        assert (f.before==1.).all()
    assert audit(t,f,start)['underfunded']==3


def test_end_censor():
    t = sample()
    t.loc[2,'vyhod'] = pd.NaT
    t.loc[2,'cena_vyhoda'] = float('nan')
    f = rows(t)
    assert f.after.iat[2]==0 and audit(t,f)['zero']==1
    t.loc[0,'vyhod'] = pd.NaT
    with pytest.raises(ValueError):
        rows(t)


def test_same_stamp():
    t = sample()
    t.loc[1,'vhod'] = t.vyhod.iat[0]
    with pytest.raises(ValueError):
        rows(t)
    t.loc[1,'vhod'] = t.vhod.iat[0]
    with pytest.raises(ValueError):
        rows(t)


@pytest.mark.parametrize('field,value',[('short',False),('deficit',1.),('sequence',3),
    ('chain',hashlib.sha256(b'bad').digest()),('sign_after',0)])
def test_corrupt(field,value):
    t = sample()
    f = rows(t)
    f.loc[1,field] = value
    with pytest.raises(ValueError):
        audit(t,f)
