import pytest
from audit_progress264 import HERE, records, risk, split, trend, reversal, verify


def test_progress():
    result=verify()
    assert result['s2']==dict(total=939,powered=807,recent=93,positive=dict(base=92,joint=84),
                              any_hit=['350B','354B','354C'])
    assert result['s3']['totals']==[277089,7260,36300]
    assert result['s3']['stages']==dict(levels=[101,(1031,'264C')],equal=[49,(4178,'256B')],
                                       omit=[44,(4178,'256B')],distinct=[8,(4178,'256B')])
    assert result['month_264']==[9,1,0]


def test_report():
    report=(HERE/'DEVELOPMENT.md').read_text()
    for r in records('development_26'):
        if (r['strategy'],r['series']) in {('S2',8),('S3',5)}:
            name=r['strategy'].replace('S','С')
            lo,hi=r['rows'][0]['id'][:-1],r['rows'][-1]['id'][:-1]
            x=r['summary']
            values=(x['total'],*x['hits'],x['all_four'])
            assert f'| {name}, {lo}–{hi} | '+' | '.join(map(str,values))+' |' in report


def test_changed_prefix():
    rows=records('development_26')
    rows[-1]['rows'][0]['status']='SKIP'
    with pytest.raises(ValueError,match='drift'):
        split(rows)


def test_wrong_cash():
    rows=records('reversal370_01')
    rows[-1]['results']['joint']['second']+=1
    with pytest.raises(ValueError,match='cash'):
        reversal(split(records('development_26')),rows)


def test_spurious_pass():
    samples=records('resample264_01')
    samples[-1]['values']['C']['nonpositive']=4
    with pytest.raises(ValueError,match='bootstrap'):
        trend(split(records('development_26')),records('trend264_01'),samples)


@pytest.mark.parametrize('name,field',[('COUNTS','counts'),('BLOCK','hits'),('MONTH','fixed')])
def test_bad_partition(name,field):
    rows=records('S3/series05/logRISK264')
    item=next(r for r in rows if r['event']==name)
    if name=='COUNTS':
        item[field][3]-=1
    else:
        item[field]+=1
    with pytest.raises(ValueError):
        risk(rows,records('resample264_01')[-1])
