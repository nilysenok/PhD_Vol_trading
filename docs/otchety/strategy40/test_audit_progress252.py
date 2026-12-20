import pytest
from audit_progress252 import HERE, axis, records, split, three, two, verify


def test_progress(capsys):
    verify()
    output=capsys.readouterr().out
    for part in ('S2 906 775 61',"S2 thresholds [0, 0, 3, 0] ['350B', '354B', '354C']",
                 'base 59','joint 52','S3 250359 6828 34140','S3 thresholds [68, 68, 69, 65] 65',
                 "S3 equal 23 (4202, '234B')", "S3 nonpositive (4202, '234B')",
                 "S3 capital ['232C', '235A', '235C', '251A', '251B', '251C']"):
        assert part in output


def test_report():
    report=(HERE/'DEVELOPMENT.md').read_text()
    for r in records('development_25'):
        if (r['strategy'],r['series']) in {('S2',8),('S3',5)}:
            name=r['strategy'].replace('S','С')
            lo,hi=r['rows'][0]['id'][:-1],r['rows'][-1]['id'][:-1]
            x=r['summary']
            values=(x['total'],*x['hits'],x['all_four'])
            assert f'| {name}, {lo}–{hi} | '+' | '.join(map(str,values))+' |' in report


def test_drift():
    source=records('development_25')
    source[-1]['rows'][2]['reported_coverage']=None
    with pytest.raises(ValueError,match='drift'):
        split(source)


def test_wrong_split():
    source=split(records('development_25'))
    details=records('reversal359_01')
    details[-1]['results']['late']['second']+=1
    with pytest.raises(ValueError,match='cash'):
        two(source,details)


def test_spurious_pass():
    source=split(records('development_25'))
    samples=records('resample252_01')
    samples[-1]['values']['B']['nonpositive']=4
    with pytest.raises(ValueError,match='bootstrap'):
        three(source,records('trend252_01'),samples)


@pytest.mark.parametrize('bad',['actual','diagnostic','sold','gap'])
def test_clock(bad):
    rows=records('S3/series05/logAXIS251')
    if bad=='actual':
        next(r for r in rows if r['event']=='ACTUAL')['held']['peak']=4
    elif bad=='diagnostic':
        next(r for r in rows if r['event']=='DIAGNOSTIC')['carried']['hourly'][1]=3
    elif bad=='sold':
        next(r for r in rows if r.get('time')=='2015-11-18 11')['held'].append('LSRG')
    else:
        next(r for r in rows if r.get('different'))['different'][0]['gap']=0
    with pytest.raises(ValueError):
        axis(rows)
