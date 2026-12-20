from io import BytesIO
import gzip
import json
import pytest
from audit_s507_release import digest,payload,MIB


def fixture(content=None):
    raw=content or b'{"columns":["a","n"],"rows":1}\n[["k",7]]\n'
    f=BytesIO()
    with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g:
        g.write(raw)
    blob=f.getvalue()
    return blob,dict(sha=digest(blob),bytes=len(blob),plain_sha=digest(raw),plain_bytes=len(raw),rows=1)


def test_one():
    assert payload(*fixture())==1


@pytest.mark.parametrize('bad',[b'{"columns":["a","n"],"rows":1}\n[[7]]\n',
    b'{"columns":["a","a"],"rows":1}\n[[2,3]]\n',
    b'{"columns":["a"],"rows":1}\n[[Infinity]]\n',
    b'{"columns":["a"],"rows":1}\n[[1],[2]]\n',
    b'{"columns":["a"],"rows":1}\n[[2]]',
    b'{"columns":["a"],"rows":1}\n'+500*b'[[2]]\n'])
def test_layout(bad):
    with pytest.raises(ValueError):
        payload(*fixture(bad))


@pytest.mark.parametrize('field,value',[('rows',True),('plain_bytes',2),('plain_bytes',64*MIB+1),
                ('sha','a'*64),('plain_sha','b'*64),('bytes',0)])
def test_bad_entry(field,value):
    raw,info=fixture()
    info[field]=value
    with pytest.raises(ValueError):
        payload(raw,info)


@pytest.mark.parametrize('extra',[b'tail',None])
def test_tail(extra):
    raw,info=fixture()
    raw+=extra or raw
    with pytest.raises(ValueError):
        payload(raw,dict(info,sha=digest(raw),bytes=len(raw)))
