import pytest
from peer607 import structure as s


def test_key_text():
    b=b'id,name\na,1\nb,"xx,yy"\n'
    assert s.decode(b,['id','name'],['id'],2)['b',]['name']=='xx,yy'


@pytest.mark.parametrize('bad',[b'key,name\na,1\nb,2',b'id,name\na,1\na,2',b'id,name\na,1',
                                b'id,name\na,1\nb,2,3',b'id,name\na,1\nb'])
def test_bad_keys(bad):
    with pytest.raises(AssertionError):
        s.decode(bad,['id','name'],['id'],2)


def test_empty():
    assert not s.decode(b'id,name\n',['id','name'],['id'],0)


def test_docs_auth():
    with pytest.raises(AssertionError):
        s.headers(b'fake')
    with pytest.raises(AssertionError):
        s.axes(b'fake',{})
