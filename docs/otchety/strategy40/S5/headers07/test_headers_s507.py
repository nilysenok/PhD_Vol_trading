import gzip
import json
import pytest
from headers07 import columns as h


def make(fields,body=b'not a json value\n'):
    raw=(json.dumps(dict(columns=fields,rows=1))+'\n').encode()+body
    data=gzip.compress(raw,compresslevel=9,mtime=0)
    return data,dict(rows=1,bytes=len(data),plain_bytes=len(raw),sha=h.digest(data),plain_sha=h.digest(raw))


@pytest.mark.parametrize('bad',['rows','bytes','plain_bytes','sha','plain_sha','tail','reuse','expand','other'])
def test_authentication(bad):
    blob,q=make(['A','B'])
    assert h.header(blob,q)==['A','B']
    if bad in ('reuse','tail'):
        blob+=blob if bad=='reuse' else b'junk'
        q.update(bytes=len(blob),sha=h.digest(blob))
    elif bad=='expand':
        q['plain_bytes']+=1
    else:
        q[bad]=0
    with pytest.raises(AssertionError):
        h.header(blob,q)


@pytest.mark.parametrize('bad',[[],[''],[None],['a','a'],['b\n'],['\x01'],'ab'])
def test_invalid_columns(bad):
    with pytest.raises(AssertionError):
        h.header(*make(bad))


def test_names_and_order():
    raw={k:{x:['first','last'] for x in h.KEYS} for k in h.FIX}
    raw['positive']['fronts']=['last','first']
    r=h.registry(raw)
    assert len(r['columns'])==2
    for mode in h.FIX:
        for name,link in r['index'][mode].items():
            assert r['columns'][link]==raw[mode][name]
    del raw['matrix']['scores']
    with pytest.raises(AssertionError):
        h.registry(raw)
