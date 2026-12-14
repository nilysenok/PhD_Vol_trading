import pytest
from inspect_pdf import clean
from followup import explicit

@pytest.mark.parametrize('slot,month,season',[('2015-04','April','Summer'),('2015-10','October','Winter')])
def test_seasonal(slot,month,season):
    text=clean(month+' 2015 Short-Term Energy and '+season+' Fuels Outlook (STEO)')
    assert explicit(text,slot,True)
    assert not explicit(text.replace('2015','2014'),slot,True)
    assert not explicit(text.replace('steo','eia'),slot,True)
    assert not explicit(text.replace(season.lower(),'autumn'),slot,True)
    assert not explicit(text,slot,False)


def test_seasonal_ordinary():
    x=clean('October 2014 Short-Term Energy Outlook and Winter Fuels Outlook')
    assert explicit(x,'2014-10',False)
