"""Independent stage checks using constructed cases with no financial inputs."""
import pytest

from audit_s602_pair import ARMS, CENTERS, PARTS, PRIMARY, TARGET, screen


def example():
    arms = {}
    for arm,peer in CENTERS.items():
        money = {f'S6-02:{arm}~{ref}:{part}:{metric}':True for ref in (peer,'ALL','N','REF')
                 for part in PARTS for metric in ('X','K')}
        arms[arm] = dict(money=money,primary=dict.fromkeys(PRIMARY,True),target=dict.fromkeys(TARGET,True),
                         insufficient=[],stage='CONTINUE',all_targets=True,later='NOT_RUN')
    for key in ('BT','BZ'):
        arms[key]['joint_B'] = True
    report = dict(views=15,tables=260,positions=255,trades=dict.fromkeys(ARMS,0),max_abs=0.,rows=0)
    return dict(calls=0,report=report,decision=arms)


def test_joint_requires_both_placements():
    r = example()
    screen(r)
    d = r['decision']
    d['BT']['money']['S6-02:BT~TT:R2:X'] = False
    d['BT']['stage'] = 'REJECT'
    with pytest.raises(ValueError,match='joint'):
        screen(r)
    d['BT']['joint_B'] = d['BZ']['joint_B'] = False
    assert screen(r)['centers']['BT']['positive']==15
    d['BT']['insufficient'] = ['TT/R1/bought_left']
    with pytest.raises(ValueError,match='gate'):
        screen(r)
    d['BT']['stage'] = 'INSUFFICIENT'
    assert screen(r)['centers']['BT']['missing']==1


@pytest.mark.parametrize('bad',[['RC/R1/left'],['REF/R2/both'],['N/R1/right']*2,['ALL/R3/right']])
def test_invalid_or_duplicate_shortfalls(bad):
    r = example()
    r['decision']['C'].update(insufficient=bad,stage='INSUFFICIENT')
    with pytest.raises(ValueError,match='support'):
        screen(r)


def test_target_separate_from_primary():
    r = example()
    d = r['decision']['A']
    d['target']['prosadka_pct'] = False
    d['all_targets'] = False
    assert screen(r)['centers']['A']['stage']=='CONTINUE'
    d['primary']['years'] = 1
    with pytest.raises(ValueError,match='schema'):
        screen(r)
