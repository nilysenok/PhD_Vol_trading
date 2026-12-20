import pytest
from audit_extend329 import account, extend, signed


def test_repeated():
    assert sum(account(n)[1]*account(n)[2] for n in range(320,330))==858-336
    assert account(327)==('bank',71,2)
    assert account(324)==('index',49,2)


def test_separated():
    previous={k:-100 for k in range(2)}
    w={0:[1]+83*[0],1:[0,1]+82*[0]}
    new=[[-1.]*84,[1.]+[-2.]*83]
    a,b=extend(previous,w,new)
    assert not a['holds'] and b['holds'] and b['combined']==-100
    new[1][0]=0
    assert not next(extend(previous,w,new))['holds']


def test_missing_first_version():
    def read(name):
        assert name.endswith('views324_01.json')
        raise ValueError('missing frozen registry')
    with pytest.raises(ValueError,match='missing frozen'):
        signed(read,324)
