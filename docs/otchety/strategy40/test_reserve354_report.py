"""Cross-check the four printed money rows and paired comparisons."""
from decimal import Decimal
import json

import pytest

from audit_reversal import HERE, signed


PINS={354:'9662a06c5183d49e943b52d64eeffa3797723e228f0380a6616044f3ee7d4514',
      355:'dd997071b97c6931fc5e5199c15f77f96da61e6d1209ad7f8d188728e459ef3c'}


def records(n):
    rows=list(map(json.loads,signed(HERE/f'reserve{n}_01.jsonl',PINS[n]).splitlines()))
    assert [r['event'] for r in rows]==['START','SOURCE']+['VERIFIED']*11+['PASS']
    assert not any(r['calls'] for r in rows)
    for name,pin in rows[0]['code'].items():
        signed(HERE/name,pin)
    data={r['mode']:r for r in rows[2:-1]}
    assert len(data)==11 and all(r['different']==[0,0] for r in data.values())
    return data


def money(s):
    return Decimal(s.replace(' ','').replace('−','-').replace(',','.'))*100


@pytest.mark.parametrize('n',PINS)
def test_money_rows(n):
    data=records(n)
    rows=[r.strip('|').split('|') for r in (HERE/'S2_RESERVE354.md').read_text().splitlines()
          if r.startswith(f'| {n},')]
    assert len(rows)==2
    for cols,m in zip(rows,['base','joint']):
        r=data[m]
        t=r['cases']['T']
        assert sum(r['common'])==int(cols[1])
        for k,col in zip(('sold','empty'),cols[2:4]):
            count,val=col.split('/')
            part=t['omitted'][k]
            assert sum(part['buys'])==int(count)
            assert sum(part['cents'])==money(val)
        assert not any(sum(t['omitted'][k]['buys']) for k in ('held','end'))
        assert sum(r['size'])==money(cols[4])
        assert sum(t['financial'])==money(cols[5])


def test_scenario_counts():
    cases=[r['cases']['B'] for r in records(354).values()]
    assert sum(sum(b['increment'])>0 for b in cases)==8
    assert sum(sum(b['financial'])>0 for b in cases)==2
    diffs={}
    for m,r in records(355).items():
        b,v=(r['cases'][k]['financial'] for k in 'BV')
        assert b[0]<min(0,v[0]) and sum(b)>0
        diffs[m]=sum(b)-sum(v)
    assert {k:v for k,v in diffs.items() if v>=0}=={'part25':32210}
