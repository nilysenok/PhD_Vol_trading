from key02.supplement import load,HERE,FAILURE,COUNTS,RUNS


def test_multiline():
    count, = load(HERE.parent/'S501_COUNT_01.json',COUNTS)
    assert count['event']=='PASS' and count['N']==20608 and count['current']==dict(S5=9499,S6=11109)
    roles = [q for q in count['publications'] if q['strategy']=='S5']
    assert len({key for q in roles for key in q['ids']})==36
    assert {q['role']:q['receipt'] for q in roles}==RUNS


def test_previous_error():
    first,failed = load(HERE/'key01/supplement01.jsonl',FAILURE)
    assert first['event']=='START' and failed['event']=='ERROR' and failed['reason']=='JSONDecodeError'
