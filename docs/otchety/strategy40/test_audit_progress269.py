import pytest
from audit_progress269 import HERE, records, split, trend, reversal, verify


def test_progress():
    result=verify()
    assert result['s2']==dict(total=960,powered=823,recent=109,positive=dict(base=113,joint=104),
                              any_hit=['350B','354B','354C'])
    assert result['s3']['totals']==[288609,7440,37200]
    assert result['s3']['stages']==[114,90,88,47,45,45,44,12,0]
    assert result['s3']['best']==(1031,'264C') and result['s3']['distinct']==(3797,'265B')


def test_report():
    report=(HERE/'DEVELOPMENT.md').read_text()
    for r in records('development_27'):
        if (r['strategy'],r['series']) in {('S2',8),('S3',5)}:
            name=r['strategy'].replace('S','С')
            lo,hi=r['rows'][0]['id'][:-1],r['rows'][-1]['id'][:-1]
            x=r['summary']
            values=(x['total'],*x['hits'],x['all_four'])
            assert f'| {name}, {lo}–{hi} | '+' | '.join(map(str,values))+' |' in report


def test_changed_prefix():
    rows=records('development_27')
    rows[-1]['rows'][0]['status']='SKIP'
    with pytest.raises(ValueError,match='drift'):
        split(rows)


def test_wrong_cash():
    rows=records('reversal377_01')
    rows[-1]['results']['joint']['second']+=1
    with pytest.raises(ValueError,match='cash'):
        reversal(split(records('development_27')),rows)


def test_spurious_pass():
    samples=records('resample269_01')
    samples[-1]['values']['C']['nonpositive']=4
    with pytest.raises(ValueError,match='bootstrap'):
        trend(split(records('development_27')),records('trend269_01'),samples)



def test_future_success_requires_review():
    rows=records('development_27')
    rows[-1]['rows'][-1]['reported_numeric_pass']=True
    with pytest.raises(ValueError,match='reassess'):
        split(rows)
