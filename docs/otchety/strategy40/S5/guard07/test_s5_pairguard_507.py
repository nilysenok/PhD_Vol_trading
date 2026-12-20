import json
import pytest
from guard07 import diagnose as d


def pack(x):
    return (json.dumps(x,sort_keys=True)+'\n').encode()


def blob(saved,signature=None):
    rows=[{},dict(status='BOUND',sources=saved),
          dict(status='PASS',source_sha=signature or d.sha(pack(saved)))]
    return b''.join(map(pack,rows))


def test_tree():
    rows=blob({'control':{'files':{'A':'a'*64,'B':'b'*64}},'list':[1]})
    current={'control':{'files':{'A':'c'*64,'C':'d'*64}},'list':[True]}
    seen=[]
    def once():
        seen.append(True)
        return current
    cmp=d.compare(rows,once,pack,d.sha(rows))
    assert seen==[True]
    assert cmp['differences']==[
        dict(path=['control','files','A'],saved='a'*64,current='c'*64),
        dict(path=['control','files','B'],saved='b'*64,current=None),
        dict(path=['control','files','C'],saved=None,current='d'*64),
        dict(path=['list'],saved=d.sha(pack([1])),current=d.sha(pack([True])))]
    data=blob(current)
    assert not d.compare(data,once,pack,d.sha(data))['differences']


@pytest.mark.parametrize('bad',[False,True])
def test_bad_proof(bad):
    raw=blob({},'0'*64)
    with pytest.raises(ValueError):
        d.compare(raw,lambda:pytest.fail('early read'),pack,'0'*64 if bad else d.sha(raw))


def test_empty_is_not_absent():
    assert list(d.differences({},dict(q=None),pack))==[
        dict(path=['q'],saved=None,current=d.sha(pack(None)))]
