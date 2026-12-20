from datetime import date
import pytest
from ruonia_retry import publication


@pytest.mark.parametrize('digits',['','.2','.81','.123','.0002','.13579','.156789','.1234567'])
def test_fractions(digits):
    t='16:11:22'+digits+'+03:00'
    stamp=publication('2017-09-13T'+t,date(2017,9,12))
    assert stamp.date()==date(2017,9,13) and stamp.timetz().isoformat()==t


@pytest.mark.parametrize('t',['16:11:60','16:11:22.','16:11:22.12345678','16:11:22x9','24:00:00'])
def test_bad(t):
    with pytest.raises(ValueError):
        publication('2017-09-13T'+t,date(2017,9,12))
