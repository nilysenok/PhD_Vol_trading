from pathlib import Path
import pytest

from audit_c131 import BASE, lines, read
from audit_s605 import CASES
from audit_s605_study import ARMS, STUDY, SYNTH, ROLES, digest, projection, dimensions, fixtures


def test_synthetic():
    assert fixtures()==[26322,29535,41895]


@pytest.mark.parametrize('name',list('CDGJPSTUVW'))
def test_dimensions(name):
    report=lines(read(STUDY/'synthetic01.jsonl',SYNTH))[-2]['details']
    assert dimensions(report)
    report[name]['rows']+=1
    assert not dimensions(report)


def test_separate_calendars():
    report=lines(read(STUDY/'synthetic01.jsonl',SYNTH))[-2]['details']
    report['D']['rows']+=18*17
    assert dimensions(report)
    report['F']['rows']+=2*18*17
    assert not dimensions(report)


def test_projections():
    events=lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    assert len(events[0]['code'])==60
    for name,pin in events[0]['code'].items():
        read(Path(name),pin)
    assert events[-1]['event']=='PASS'
    assert [r['name'] for r in events if r['event']=='BEGIN']==ARMS*6
    receipts=iter([r for r in events if r['event']=='ROLE'])
    for case,pin in CASES.items():
        rows=lines(read(BASE/f'S605_{case}_01/wave.jsonl',pin))
        for role in ROLES:
            inv,=[r['inventory'] for r in rows if r['event']=='PUBLISHED' and r['role']==role]
            subset=projection(inv)
            assert next(receipts)==dict(event='ROLE',role=role,signatures=188,calls=0,
                                        decision="SYNTHETIC",scope=case+"_01",
                                        keys=digest(str(sorted(subset.items())).encode()))
            prefix,=[k for k in subset if k.endswith('/prefix.parquet')]
            without={k:v for k,v in inv.items() if k!=prefix}
            with pytest.raises(ValueError):
                projection(without)
    assert next(receipts,None) is None
