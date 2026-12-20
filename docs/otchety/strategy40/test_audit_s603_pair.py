"""Check the distinct support and monetary conditions of the third S6 round."""
import pytest

from audit_s603_pair import ARMS, PARTS, PRIMARY, TARGET, screen


def example():
    arms = {}
    for arm,peers in [('A',['EARLY']),('B',['UPPER']),('C',['BASE','EQ'])]:
        money = {f'S6-03:{arm}~{ref}:{part}:{metric}':True for ref in peers+['ALL','BOUNCE','REF']
                 for part in PARTS for metric in ('X','K')}
        money.update({f'{arm}:{part}:D':True for part in PARTS})
        arms[arm] = dict(money=money,primary=dict.fromkeys(PRIMARY,True),target=dict.fromkeys(TARGET,True),
                         insufficient=[],stage='CONTINUE',all_targets=True,later='NOT_RUN')
    report = dict(views=15,tables=260,positions=255,trades=dict.fromkeys(ARMS,0),max_abs=0.,rows=0)
    return dict(calls=0,report=report,decision=arms)


def test_missing_matches_precede_monetary_rejection():
    r = example()
    assert [v['positive'] for v in screen(r)['centers'].values()]==[18,18,22]
    d = r['decision']['C']
    d['money']['C:R1:D'] = False
    with pytest.raises(ValueError,match='gate'):
        screen(r)
    d['stage'] = 'REJECT'
    assert screen(r)['centers']['C']['positive']==21
    d['insufficient'] = ['D/R1/left','D/R1/right','D/R2/left']
    with pytest.raises(ValueError,match='gate'):
        screen(r)
    d['stage'] = 'INSUFFICIENT'
    assert screen(r)['centers']['C']['missing']==3


@pytest.mark.parametrize('bad',[['EQ/R1/both'],['BASE/R2/left'],['D/R1/both'],
                                ['D/R2/right']*2,['BOUNCE/R3/right']])
def test_unknown_or_repeated_groups(bad):
    r = example()
    r['decision']['C'].update(insufficient=bad,stage='INSUFFICIENT')
    with pytest.raises(ValueError,match='support'):
        screen(r)


@pytest.mark.parametrize('key',['S6-03:C~EQ:R1:K','C:R2:D'])
def test_cannot_drop_a_contrast(key):
    r = example()
    del r['decision']['C']['money'][key]
    with pytest.raises(ValueError,match='schema'):
        screen(r)
