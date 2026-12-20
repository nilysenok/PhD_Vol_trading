"""Cross-book attribution and deadline checks on receipts and constructed examples."""
from decimal import Decimal
import json

import pytest

from audit_sales285 import HERE, SCENARIOS, signed, validate

PIN='556a2a4f22480b8b4a2ccbbbfaede87c6a9b63e5310f1f6163db50901b719866'


def scenarios():
    lines=list(map(json.loads,signed(HERE/'sales285_01.jsonl',PIN).splitlines()))
    assert lines[-1]['event']=='PASS' and lines[-1]['books']==187
    assert all(r['calls']==0 for r in lines)
    assert sum(r['event']=='BOOK' for r in lines)==187
    result={r['mode']:r for r in lines if r['event']=='MATCH'}
    assert set(result)==set(SCENARIOS)
    return result


def test_attribution():
    for result in scenarios().values():
        assert result['orders']==1100 and result['common']==[543,544]
        items=result['amounts']
        assert len(items)==17
        for row in items.values():
            assert row['missing']==13 and row['outside']==[0,0]
            assert [x+y for x,y in zip(row['common'],row['scale'])]==row['actual']
        for left,right in [('282C','282B'),('282C','285T'),('285D','285T'),('283A','283B')]:
            assert all(x>y for x,y in zip(items[left]['common'],items[right]['common']))


def test_printed():
    data=scenarios()
    base=data['base']['amounts']
    joint=data['joint']['amounts']
    intro=(HERE/'REVERSAL_AUDIT.md').read_text().split('## Сдвиг времени покупки')[0]
    rows=[r.strip('|').split('|') for r in intro.splitlines() if r.startswith('| 28')]
    assert len(rows)==7
    for name,*values in rows:
        k=name.split()[0]
        r=base[k]
        numbers=[int(100*Decimal(s.replace(' ','').replace('−','-').replace(',','.'))) for s in values]
        assert numbers==[*r['common'],sum(r['common']),sum(r['scale']),sum(r['actual']),sum(joint[k]['common'])]
    for left,right in [('282C','282B'),('282C','285T'),('285D','285T'),('283A','283B')]:
        diff=sum(base[left]['common'])-sum(base[right]['common'])
        assert f'{diff//100:,},{diff%100:02d}'.replace(',', ' ', 1)+' ₽' in intro


@pytest.mark.parametrize('k,due,order',[
    ('282A',17,17),('282B',52,52),('282C',57,0),('283A',61,0),
    ('283B',64,0),('284A',47,47),('284C',101,0),('285B',65,0),('285T',62,0)])
def test_nominal_time(k,due,order):
    row=dict(buy=11,due=due,sell=due,q=1,early_due=order,early_miss=False)
    validate(k,10,row,1)
    with pytest.raises(ValueError):
        validate(k,10,dict(row,due=due-1),1)
    with pytest.raises(ValueError):
        validate(k,10,dict(row,sell=due+54),1)


def test_failed_sale():
    row=dict(buy=11,due=224,sell=224,q=1,early_due=17,early_miss=True)
    validate('282A',10,row,1)
    with pytest.raises(ValueError):
        validate('282A',10,dict(row,early_miss=False),1)
    with pytest.raises(ValueError):
        validate('282A',10,dict(row,q=0,sell=-1,due=0,net=0),1)
