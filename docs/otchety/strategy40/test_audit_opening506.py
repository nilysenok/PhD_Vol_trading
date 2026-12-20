import pytest
from audit_opening506 import LEGS,UNIT,decompose,run


def example(mark=False):
    fee=UNIT*(1 if mark else 2)/2000
    net=.002*UNIT-fee
    row=dict(n=1,sale='RIGHT_EDGE' if mark else 'ON_TIME',net_sum=net,before_sum=.007)
    for k in LEGS+['net','before']:
        row[k+'_n']=1
    row.update({k+'_sum':.001 for k in LEGS})
    row['closing_sum']=.05
    if mark:
        row.update(holding_sum=None,holding_n=0)
    return row,dict(n=1,gross=.002*UNIT/17,fee=fee/17,net=net/17)


@pytest.mark.parametrize('end',[True,False])
def test_separate_price_and_earnings(end):
    row,paid=example(end)
    result=decompose([row],[paid])
    assert result['bp']['before']==pytest.approx(70)
    assert result['bp']['net']==pytest.approx(15 if end else 10)
    assert ('holding' not in result['bp'])==end


@pytest.mark.parametrize('field',['gap_sum','queue_sum','net_sum'])
def test_change_leg(field):
    row,paid=example()
    row[field]+=.0001
    with pytest.raises(ValueError,match='component'):
        decompose([row],[paid])


def test_scope():
    with pytest.raises(ValueError,match='scope'):
        run('../opening506_01.jsonl')
