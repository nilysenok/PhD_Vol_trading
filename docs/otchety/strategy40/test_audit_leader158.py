import json

import numpy as np
import pytest

from audit_leader158 import overlap, partition


def test_exits_and_replacements():
    a = {(0,1):(5,2.), (1,2):(7,-1.), (3,1):(9,3.), (4,1):(4,2.)}
    b = {(0,1):(6,5.), (1,2):(5,-2.), (2,1):(6,1.), (4,1):(4,2.)}
    x = overlap(a,b)
    assert x['shared']==3 and x['added']==x['skipped']==1
    assert x['before']['net']==-3 and x['after']['net']==1
    assert x['switch']==2 and x['common']==-2
    assert json.loads(json.dumps(x))==x


def test_first_open_exit_and_year_end_position():
    book = {(0,10):(18,5.), (0,19):(27,2.), (1,14):(17,1.)}
    net = np.array([[7.,1.],[0.,0.]])
    a,b = partition(book,net,27,1)
    assert a=={(0,10):(18,7.), (1,14):(17,1.)}
    assert b=={(0,10):(18,-2.), (0,19):(27,2.)}
    with pytest.raises(ValueError,match='overlap'):
        partition({**book,(0,15):(16,1.)},net,27,1)
    with pytest.raises(ValueError,match='half per stock'):
        partition(book,net+1,27,1)


def test_signed_bridge_contribution_is_additive():
    from audit_leader158 import HERE
    records = [json.loads(s) for s in (HERE/'leader158_02.jsonl').read_text().splitlines()]
    assert records[-1]['event']=='PASS' and all(r['calls']==0 for r in records)
    for peer in ('H','K0','K1','D','E'):
        full, = [r for r in records if r.get('peer')==peer and r['event']=='BRIDGE']
        parts = [r for r in records if r.get('peer')==peer and r['event']=='PART']
        assert [x['part'] for x in parts]==['h1','h2']
        for k in ('common','switch','added_net','skipped_net'):
            assert abs(sum(p[k] for p in parts)-full[k])<1e-10
        assert abs(full['total']-full['common']-full['switch'])<1e-10
