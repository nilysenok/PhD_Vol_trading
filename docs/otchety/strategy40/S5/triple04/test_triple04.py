"""All inputs and all digests below are invented for these tests."""
from fractions import Fraction as Q
import json
import pytest

from . import receive as r
from .economy import Bounds,printed,per_order,normalize,threshold,separate


def fixture():
    raw={k:('# Note '+k+'\n| Foo | Data |\n| -- | -- |\n| A | 1 |\n').encode()
         for k in r.NAMES}
    pins={k:dict(rev=v or 'ab12345de',sha=r.digest(raw[k])) for k,v in r.NAMES.items()}
    return pins,raw


def test_receipt(tmp_path):
    p=tmp_path/'joint01.jsonl'
    pins,raw=fixture()
    seen=[]

    def get(name,rev):
        assert json.loads(p.read_bytes())['event']=='START' and name not in seen
        assert pins[name]['rev']==rev
        seen.append(name)
        return raw[name],raw[name]

    sha,texts=r.once(p,pins,{},get)
    assert seen==list(r.NAMES)
    a,report=r.journal(p,sha)
    assert a['pins']==pins
    for name in seen:
        assert texts[name].encode()==raw[name]
        assert report[name]['rows'][-1]==[4,'| A | 1 |']
    with pytest.raises(FileExistsError):
        r.once(p,pins,{},get)
    with pytest.raises(ValueError):
        r.journal(p,'a'*64)


@pytest.mark.parametrize('bad',r.NAMES)
@pytest.mark.parametrize('which',['copy','git','both'])
def test_forgery(tmp_path,monkeypatch,bad,which):
    pins,raw=fixture()
    p=tmp_path/'joint01.jsonl'
    monkeypatch.setattr(r,'extract',lambda data:pytest.fail('decoded before binding'))
    def changed(key,rev):
        x=raw[key]
        return tuple(x+b'-' if key==bad and which in (part,'both') else x
                     for part in ('git','copy'))
    with pytest.raises(ValueError,match='digest'):
        r.once(p,pins,{},changed)
    a,b=map(json.loads,p.read_bytes().splitlines())
    assert b['event']=='STOP' and b['calls']==a['calls']==0


def test_scope():
    pins,_=fixture()
    a,b,*_=pins
    for broken in ({k:pins[k] for k in pins if k!=a},
                   {**pins,'extra':pins[a]},
                   {**pins,b:pins[a]},
                   {**pins,a:dict(rev='../other',sha='a'*64)},
                   {**pins,a:dict(rev=pins[a]['rev'],sha='x'*64)}):
        with pytest.raises(ValueError):
            r.validate(broken)


@pytest.mark.parametrize('bad',['nan','1_000','2,30 млн','+','1.1.1','Inf'])
def test_bad(bad):
    with pytest.raises(ValueError):
        printed(bad)


def test_fee():
    p=printed('−0,1000')
    assert per_order(p,17,Q(2000,2001)).contains(Q(-2001,200))
    assert per_order(p,0,Q(1)) is None and per_order(None,8,1) is None
    assert per_order(p,17,None) is None
    with pytest.raises(ValueError):
        per_order(p,-1,Q(1))
    fee,cost=threshold(printed('10,45'),10,printed('1,1'))
    assert fee.sign()==-1 and cost.sign()==1
    assert threshold(None,10)==(None,None) and threshold(10,10)[0].sign()==0
    assert threshold(printed('10,00'),10)[0].sign() is None


def test_scale():
    assert normalize(12,10,5,4).mid()==Q(-2,5)
    assert normalize(10,12,4,5).mid()==Q(2,5)
    a,b=printed('2,00'),printed('2,0')
    assert normalize(-1,-1,a,b).sign() is None
    assert normalize(2,0,1,1).sign()==1
    for missing in [None,printed('0,0'),0]:
        assert normalize(1,1,missing,1) is None
    with pytest.raises(ZeroDivisionError):
        a/printed('0,0')
    with pytest.raises(ValueError):
        Bounds.point(0.25)


def test_night():
    night,other=separate(printed('-2,8'),printed('−1,0'),None,printed('−2,0'))
    assert night.contains(Q(-9,5)) and other.contains(Q(1,5))
    assert separate(2,2,0,None)==(0,None)
    assert separate(0,None,None,0)==(None,None)
    with pytest.raises(ValueError):
        separate(0,2,3,None)
