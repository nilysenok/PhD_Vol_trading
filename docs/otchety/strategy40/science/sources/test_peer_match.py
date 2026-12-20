import pytest
if __package__:
    from . import peer_match as m
else:
    import peer_match as m


@pytest.mark.parametrize('size,patterns,states',[(2,2,162),(3,6,4374)])
def test_exact(size,patterns,states):
    assert m.verify(size)==(patterns,states)


@pytest.mark.parametrize('a,b',[('aa','bc'),('abc','de'),('',''),('a','b'),('ab','bc')])
def test_bad_universe(a,b):
    with pytest.raises(ValueError):
        m.design(a,b)


def test_missing_donor():
    real,control,mate=m.design('ab','cd')
    with pytest.raises(ValueError):
        m.contrasts(dict(a=1,b=1,c=1),real,control)


def test_asymmetric_eligibility():
    real,control,mate=m.design('abc','def')
    z=m.contrasts(dict(a=0,b=1,c=1,d=0,e=0,f=0),real,control)
    assert z['a']==1 and z['d']==-1
    assert sum(z.values())==0 and z['a']+z['b']!=0


def test_common_motion():
    r,c,_=m.design('abc','def')
    assert set(m.contrasts(dict.fromkeys('abcdef',3),r,c).values())=={0}
