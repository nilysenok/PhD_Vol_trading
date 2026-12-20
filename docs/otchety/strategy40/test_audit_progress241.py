import pytest

from audit_progress241 import HERE, check_three, check_two, records, split, verify


def test_results(capsys):
    verify()
    output=capsys.readouterr().out
    for part in ('S2 867 740 26','S2 thresholds [0, 0, 0, 0]','joint 27 14348826 6540458 [695]',
                 'S3 226995 6432 32160','S3 thresholds [35, 35, 36, 34] 34',
                 'S3 equal 8', "S3 nonpositive (4202, '234B') 10000",
                 "S3 capital ['232C', '235A', '235C']"):
        assert part in output


def test_signed_table():
    report=(HERE/'DEVELOPMENT.md').read_text()
    for r in records('development_24'):
        key=r['strategy'],r['series']
        if key in {('S2',8),('S3',5)}:
            name=r['strategy'].replace('S','С')
            lo,hi=r['rows'][0]['id'][:-1],r['rows'][-1]['id'][:-1]
            x=r['summary']
            values=(x['total'],*x['hits'],x['all_four'])
            assert f'| {name}, {lo}–{hi} | '+' | '.join(map(str,values))+' |' in report


def test_drift():
    source=records('development_24')
    source[0]['rows'][0]['metrics'][1]+=0.01
    with pytest.raises(ValueError,match='previous metrics'):
        split(source)


def test_wrong_drawdown():
    source=split(records('development_24'))
    details=records('reversal346_01')
    details[-1]['results']['base']['drawdown_pct']*=-1
    with pytest.raises(ValueError,match='S2 metric'):
        check_two(source,details)


def test_wrong_split():
    source=split(records('development_24'))
    details=records('reversal346_01')
    details[-1]['results']['late']['second']+=1
    with pytest.raises(ValueError,match='financial halves'):
        check_two(source,details)


@pytest.mark.parametrize('bad_source',[True,False])
def test_wrong_bootstrap(bad_source):
    source=split(records('development_24'))
    samples=records('resample241_01')
    if bad_source:
        samples[-1]['pin']=samples[-2]['pin']
    else:
        samples[-1]['values']['A']['nonpositive']=4
    with pytest.raises(ValueError,match='S3 association' if bad_source else 'bootstrap decision'):
        check_three(source,records('trend241_01'),samples)
