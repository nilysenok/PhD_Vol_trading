"""Cross-check rolling windows and sensitivity, reading only signed receipts."""
import pytest

from audit_progress289 import records, split, trend, probabilities, verify


def test_receipts():
    result=verify()
    a,b,p=map(result.get,('s2','s3','risk'))
    assert (a['total'],a['powered'],a['recent'])==(1020,876,53)
    assert a['profits']==dict(base=['396C'],joint=['385B'])
    assert a['positive']==dict(base=0,joint=0)
    assert [v[0] for v in a['positive_days']]==['389A','389B']
    assert all(v[1][0]<0 and v[1][1]<0 for v in a['positive_days'])
    assert b['totals']==[336939,8160,40800]
    assert b['stages']==[59,45,42,33,29,25,24,11,0]
    assert b['frontier']==['275C','276A','276B','285B','285C','286B']
    assert b['best']==b['distinct']==p['rarest']==(3060,'275C')
    assert p['positive_after_one']==['275C'] and not p['positive_after_two']
    assert p['r2_after_one']==0
    assert 0.30028<p['floors'][0][0]<p['floors'][1][0]<0.30306


@pytest.mark.parametrize('bad',['money','order','counts','pin','duplication'])
def test_tamper(bad):
    current=records('development_28')
    summaries=records('trend289_01')
    samples=records('resample289_01')
    if bad=='order':
        current[-1]['rows'].reverse()
    if bad=='money':
        next(r for r in summaries if r.get('key')=='275C' and r.get('control')=='K0')['h1']['main']+=1
    if bad=='counts':
        samples[-1]['values']['C']['nonpositive']+=1
    if bad=='pin':
        samples[-1]['pin']='0'*64
    if bad=='duplication':
        samples.append(samples[-1])
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        by=split(current)
        trend(by,summaries,samples)
        probabilities(by,summaries,samples)
