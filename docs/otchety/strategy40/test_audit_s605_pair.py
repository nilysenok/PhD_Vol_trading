"""Exercise the independent checker with artificial receipts only."""
import pytest

from audit_s605_pair import (BASE, CHECK, PROOF, fixtures, lines, read, requirements, screen)


def sample():
    pin=lines(read(PROOF,CHECK))[-3]['sha']
    return lines(read(BASE/'S605_test_cash_01.jsonl',pin))[-2]


def test_catalogue():
    results=fixtures()
    assert results['cash']['over6']=={}
    assert sum(results['positive']['over6'].values())==1257
    assert sum(len(requirements(k)[1]) for k in 'ABC')==200
    keys=set.union(*(requirements(k)[0] for k in 'ABC'))
    assert len(keys)==100 and sum(k.startswith('S6-05:') for k in keys)==76


@pytest.mark.parametrize('bad',['money','group','reason','decision','clock','book','target',
                                'cost','empty','support','threshold','duplicated','unexpected'])
def test_tampering(bad):
    obj=sample()
    b=obj['decision']['B']
    if bad=='money':
        b['money']['B~BF:R1:mistake']=b['money'].pop('B~BF:R1:D')
    if bad=='group':
        b['insufficient'][-1]='AU/R2/both'
    if bad=='reason':
        b['insufficient'].pop()
    if bad=='decision':
        b['stage']='REJECT'
    if bad=='clock':
        obj['report']['long']['REF']=1
    if bad=='book':
        del obj['report']['trades']['C']
    if bad=='target':
        b['all_targets']=True
    if bad=='cost':
        b['money']['B:R1:X']=1
    if bad=='empty':
        b['money']['B:R1:net']=None
    if bad=='support':
        obj['report']['absent']=0
    if bad=='threshold':
        obj['report'].update(dates=20,papers=5)
    if bad=='duplicated':
        b['insufficient'].append(b['insufficient'][0])
    if bad=='unexpected':
        b['primary']['unregistered']=False
    with pytest.raises(ValueError):
        screen(obj)


def test_possible_continuation_requires_all_payments_and_primary():
    obj=sample()
    obj['report'].update(dates=20,papers=5,insufficient=0,absent=0)
    for k,row in obj['decision'].items():
        row.update(insufficient=[],stage='CONTINUE')
        row['primary']=dict.fromkeys(row['primary'],True)
        row['money']=dict.fromkeys(row['money'],True)
    assert screen(obj)['centers']['B']['positive']==26
    b=obj['decision']['B']
    b['money']['B~BF:R2:D']=False
    b['stage']='REJECT'
    assert screen(obj)['centers']['B']['positive']==25
    b['money']['B~BF:R2:D']=None
    with pytest.raises(ValueError):
        screen(obj)
