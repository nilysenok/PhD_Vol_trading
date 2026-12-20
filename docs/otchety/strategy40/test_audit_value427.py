from decimal import Decimal as D
import pytest
import audit_value427 as a


def entry():
    u='S2.10.423.v1.screen.t.X.net'
    x=dict(id=u,role='screen',environment='t',target='X',metric='net',family='additional')
    y=dict(id=u,before_2019='',since_2019='',p_raw='',p_upper='1',family='additional',
           joint_sign='incomplete',attempt='s423a')
    return x,y


@pytest.mark.parametrize('bad',[dict(attempt='s423b'),dict(before_2019='3'),dict(p_upper='.05'),
                                dict(joint_sign='positive'),dict(p_raw='1'),dict(family='primary')])
def test_stop(bad):
    x,y=entry()
    assert a.validate(423,x,y) is None
    with pytest.raises(ValueError):
        a.validate(423,x,{**y,**bad})


def test_gain():
    x,y=entry()
    x['id']=y['id']=x['id'].replace('.v1.','.v2.')
    y.update(before_2019='4',since_2019='0',joint_sign='failed',attempt='s423b')
    assert a.validate(423,x,y)==(4,0)


def test_scales():
    values={('late','J','m'):(D('1e35'),D(-5)),('t','Q','m'):(D('1e35'),D(-4)),
            ('late','JQ','m'):(D('0'),D('-1'))}
    assert a.compare(values,'late','JQ','m')==(0,-1)
    values['late','JQ','m']=(D(0),D(1))
    with pytest.raises(ValueError):
        a.compare(values,'late','JQ','m')


def test_count():
    assert sum(a.COUNTS)==8511 and sum(a.SCREENS)==1284
    assert len(set(a.PINS))==len(a.COUNTS)==len(a.SCREENS)==10
