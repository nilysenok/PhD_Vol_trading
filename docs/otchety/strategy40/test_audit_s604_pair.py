"""Signed synthetic receipts only. No strategy runner or live OOS sources."""
from pathlib import Path
import pytest

from audit_s604 import CASES
from audit_s604_pair import (ARMS,BASE,CHECK,PROOF,STUDY,SYNTH,ROLES,digest,fixtures,
                             lines,projection,read,requirements,screen)


def sample():
    pin=lines(read(PROOF,CHECK))[-3]['sha']
    return lines(read(BASE/'S604_test_cash_01.jsonl',pin))[-2]


def test_catalogue():
    results=fixtures()
    assert results['cash']['over6']=={}
    assert results['positive']['over6']=={k:102 for k in ARMS if k.startswith('E_')}
    assert len(set.union(*(requirements(k)[1] for k in 'ABC')))==192
    keys=set.union(*(requirements(k)[0] for k in 'ABC'))
    assert len(keys)==162 and sum(k.startswith('S6-04:') for k in keys)==100


@pytest.mark.parametrize('bad',['money','group','reason','decision','clock','book','target','cost'])
def test_tampering(bad):
    obj=sample()
    b=obj['decision']['B']
    if bad=='money':
        b['money']['D_A_R2']=b['money'].pop('D_W_R2')
    if bad=='group':
        b['insufficient'][-1]='HA/LO/R2/both'
    if bad=='reason':
        b['failed'].pop()
    if bad=='decision':
        b['stage']='REJECT'
    if bad=='clock':
        obj['report']['long']['E_B']=1
    if bad=='book':
        del b['books']['E_B']
    if bad=='target':
        b['all_targets']=True
    if bad=='cost':
        b['money']['positive_B_R1']=1
    with pytest.raises(ValueError):
        screen(obj)


def test_possible_continuation_requires_all_payments_and_primary():
    obj=sample()
    b=obj['decision']['B']
    b.update(failed=[],insufficient=[],stage='CONTINUE')
    for row in b['books'].values():
        row['primary']=dict.fromkeys(row['primary'],True)
    b['money']=dict.fromkeys(b['money'],True)
    assert screen(obj)['centers']['B']['positive']==58
    b['money']['D_W_R2']=False
    with pytest.raises(ValueError,match='gate'):
        screen(obj)
    b['stage']='REJECT'
    assert screen(obj)['centers']['B']['positive']==57


def test_projections():
    events=lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    assert len(events[0]['code'])==66
    for name,pin in events[0]['code'].items():
        read(Path(name),pin)
    assert events[-1]['event']=='PASS'
    assert [r['name'] for r in events if r['event']=='BEGIN']==ARMS*6
    receipts=iter([r for r in events if r['event']=='ROLE'])
    for case,pin in CASES.items():
        rows=lines(read(BASE/f'S604_{case}_01/wave.jsonl',pin))
        for role in ROLES:
            inv,=[r['inventory'] for r in rows if r['event']=='PUBLISHED' and r['role']==role]
            subset=projection(inv)
            assert next(receipts)==dict(event='ROLE',role=role,signatures=216,
                                        keys=digest(str(sorted(subset.items())).encode()))
            prefix,=[k for k in subset if k.endswith('/prefix.parquet')]
            without={k:v for k,v in inv.items() if k!=prefix}
            with pytest.raises(ValueError):
                projection(without)
    assert next(receipts,None) is None
