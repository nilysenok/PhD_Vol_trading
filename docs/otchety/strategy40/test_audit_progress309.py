"""Cross-check rolling windows and sensitivity, reading only signed receipts."""
import pytest

from audit_progress309 import records, split, trend, probabilities, verify


def test_receipts():
    result=verify()
    a,b,p=map(result.get,('s2','s3','risk'))
    assert (a['total'],a['powered'],a['recent'])==(1080,927,104)
    assert a['profits']==dict(base=['396C','400C','413A','414A','414B','414C','416B'],
                              joint=['385B','414A','414B','414C'])
    assert a['positive']==dict(base=4,joint=3)
    assert [v[0] for v in a['positive_days']]==['389A','389B','405A']
    assert all(v[1][0]<0 and v[1][1]<0 for v in a['positive_days'])
    assert b['totals']==[388869,8880,44400]
    assert b['stages']==[114,84,80,60,55,49,46,15,0]
    assert b['frontier']==['275C','276A','276B','285B','285C','286B','294C','302B','304B','306C','309C']
    assert b['best']==b['distinct']==p['rarest']==(3060,'275C')
    assert p['positive_after_one']==['275C'] and not p['positive_after_two']
    assert p['r2_after_one']==0
    assert [row['min_fail'] for row in p['sensitivity']]==[3060,3742,4603,4720]
    assert [row['h1+h2'] for row in p['sensitivity']]==[[20,1,0],[25,0,0],[28,0,0],[11,0,0]]
    assert [row['h2'] for row in p['sensitivity']]==[[21,1,0],[26,0,0],[29,0,0],[16,0,0]]
    assert 0.30028<p['floors'][0][0]<p['floors'][1][0]<0.30306


@pytest.mark.parametrize('bad',['money','order','counts','pin','duplication'])
def test_tamper(bad):
    current=records('development_29')
    summaries=records('trend309_01')
    samples=records('resample309_01')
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
