import csv
import pytest
from peer605.sample import keys,ORDER,decode,digest


def ledger():
    matches=[dict(a=a,b='0',part=p) for a,b,p in ORDER]
    sensitivity=[dict(a=a,b=b,part=p,skip='all') for a,b,p in ORDER]
    return dict(matched=matches,sensitivity=sensitivity,
                orientation=[q.copy() for q in sensitivity for _ in range(32)])


def test_control_identity():
    t=ledger()
    t['matched'][3]['b']=''
    keys(t)
    assert t['matched'][3]==dict(a='A',b='',control='AF',part='R2')
    assert t['matched'][10]==dict(a='C',b='0',control='CS',part='R1')


@pytest.mark.parametrize('name,i,field,new',[
    ('matched',0,'b','AJ'),('matched',12,'b','inf'),('matched',11,'part','R1'),
    ('sensitivity',0,'b','AF'),('orientation',320,'b','CG'),('orientation',447,'part','R1')])
def test_control_corruption(name,i,field,new):
    t=ledger()
    t[name][i][field]=new
    with pytest.raises(ValueError):
        keys(t)


@pytest.mark.parametrize('raw',[b'b,b\n1,0\n',b'a,b\n1\n',b'a,b\n1,0,2\n'])
def test_malformed_headers(raw):
    with pytest.raises(ValueError):
        decode(raw,dict(rows=1,bytes=len(raw),sha=digest(raw)))


def test_signed_bytes():
    raw=b'a,b\nA,0\n'
    meta=dict(rows=1,bytes=len(raw),sha=digest(raw))
    assert decode(raw,meta)==[dict(a='A',b='0')]
    with pytest.raises(ValueError):
        decode(raw.replace(b'A',b'B'),meta)
