from fractions import Fraction
from itertools import product
import pytest
from peer606.decide import expected, report
from peer606.universe import PRIMARY, PART, BOOKS, D_KEYS, support_keys
from peer606.invariants import Difference


def sample(missing=False):
    pairs = {(*p,r):dict(pass_X='True',pass_K='True',delta_net='2')
             for p,r in product(PRIMARY,PART)}
    values = {(p,r,g):dict(daily_net='1',daily_xs='1')
              for p,r,g in product(BOOKS,PART,('DAY','prompt'))}
    differences = dict.fromkeys(D_KEYS, Difference(20,(Fraction(1),)*3, True))
    support = {k:dict(status='PASS',tickers=5,dates=20) for k in support_keys()}
    if missing:
        differences['A','Z','R2']=Difference(0,(None,)*3,None)
        support['A','Z','R2','D_left'].update(status='INSUFFICIENT',dates='0')
    tests = {k:dict(passed='' if v is None else str(v),
                    stage='INSUFFICIENT' if missing and k[0]=='A' else 'CONTINUE')
             for k,v in expected(values,pairs,differences).items()}
    return dict(pairs=pairs,amounts=values,tests=tests,support=support),differences


def test_all_yes():
    data,d = sample()
    result = report(data,d)
    assert sum(v['passed'] for v in result.values())==202
    assert sum(v['supported'] for v in result.values())==290


def test_unknown():
    data,d = sample(True)
    result = report(data,d)
    assert result['A']['absent']==['D:A~Z:R2']
    data['tests']['A','D:A~Z:R2']['passed']='False'
    with pytest.raises(ValueError):
        report(data,d)


@pytest.mark.parametrize('bad', ['sign','label','support','number'])
def test_mixed(bad):
    data,d = sample()
    if bad=='sign':
        data['amounts']['E_A','R1','prompt']['daily_xs']='-1'
    elif bad=='label':
        del data['tests']['C','S6-06:E_C~E_CU:R2:K']
    elif bad=='support':
        data['support']['E_B','TIME','R1','prompt']['dates']=19
    else:
        data['pairs']['E_A','REF','R2']['delta_net']='0'
    with pytest.raises(ValueError):
        report(data,d)
