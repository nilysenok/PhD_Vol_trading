from peer605.ratios import ratio,truth
import pytest


def test_sign_and_zero():
    assert ratio(dict(weight='1',q='0',q_ratio='0/1',q_sign='0'),'q')==0
    assert ratio(dict(weight='0',q='',q_ratio='',q_sign=''),'q') is None
    with pytest.raises(ValueError):
        ratio(dict(weight='0',q='0',q_ratio='0/1',q_sign='0'),'q')
    assert truth('True') and not truth('False')


@pytest.mark.parametrize('bad',[dict(q_sign='0'),dict(q_ratio='1/2'),dict(q='0')])
def test_near_zero(bad):
    r=dict(weight='5',q='-1e-18',q_ratio='-1/1000000000000000000',q_sign='-1')
    assert ratio(r,'q')==-1
    with pytest.raises(ValueError):
        ratio({**r,**bad},'q')
