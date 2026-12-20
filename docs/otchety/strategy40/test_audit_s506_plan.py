import pytest
from audit_s506_plan import fields, limits, estimate


def test_evidence():
    assert estimate()[-1]['charges']==[811241472,911704064]
    assert limits()['E_GA','requests']==62084
    assert limits()['E_REF','requests']==31042


def field(name='ticker',typ='double'):
    return [name,typ,True,'DOUBLE','None','NONE','float64','float64']


def test_empty_numeric():
    x,y=field(),field(typ='string')
    assert fields('author','trades',[x],[y])==[['ticker','double','string']]


@pytest.mark.parametrize('bad',('role','kind','name','unknown','nullable','type','null'))
def test_incompatible(bad):
    x,y=field(),field(typ='string')
    if bad=='name':
        y[0]='stock'
    if bad=='unknown':
        x[0]=y[0]='stock'
    if bad=='nullable':
        x[2]=False
    if bad=='type':
        y[1]='binary'
    if bad=='null':
        y[1]='null'
    with pytest.raises(ValueError):
        fields('independent' if bad=='role' else 'author',
               'cash' if bad=='kind' else 'trades',[x],[y])
