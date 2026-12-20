from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read():
    raw=(HERE/'queue359_01.jsonl').read_bytes()
    pin=sha256(raw).hexdigest()
    assert pin in (HERE/'S2_QUEUE359.md').read_text()
    records=list(map(json.loads,raw.splitlines()))
    assert records[0]['event']=='START' and all(v['calls']==0 for v in records)
    for name,value in records[0]['code'].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==value
    assert [r['event'] for r in records]==['START']+2*(['SOURCE']+11*['MATCH'])+['PASS']
    data={(r['n'],r['mode']):r for r in records if r['event']=='MATCH'}
    assert len(data)==22 and len(set(r['source'] for r in data.values()))==1
    return data


def test_released_summary_and_signed_details():
    results=read()
    assert sum(len(v['orders']) for v in results.values())==143
    assert {sum(o['blocked']) for v in results.values() for o in v['orders'].values()}=={1100}
    markdown=(HERE/'S2_QUEUE359.md').read_text()
    after=[]
    for n in (358,359):
        for k,r in zip('ABC','TUV' if n==358 else 'TTT'):
            a=[v['pairs'][k] for (m,_),v in results.items() if m==n]
            after.extend(sum(e['without']['cents']) for e in a)
            wins=sum(sum(e['financial'])>0 for e in a)
            both=sum(min(e['financial'])>0 for e in a)
            assert all(min(e['without']['cents'])<=0 for e in a)
            assert f'| {n} {k}−{r} | {wins} | {both} | 0 |' in markdown
    assert len(after)==66 and sum(v<0 for v in after)==57 and after.count(0)==9


def test_direct_refusals_and_cash():
    b=read()[359,'joint']['pairs']['B']
    assert b['same_refusal']==b['added_by_reason']['5']==[[8,5709966],[8,2929919]]
    assert b['added_by_reason']['3']==[[2,-647697],[0,0]]
    assert b['added_by_reason']['4']==[[0,0],[1,-140338]]
    assert b['lost']==[[6,694351],[4,2715451]]
    assert b['common']==[[364,8009],[380,-90378]]
    assert b['financial']==[4375927,-16248]
    assert b['without']['cents']==[1507983,-3734504]
    for i,cents in enumerate(b['financial']):
        assert cents==sum(b[k][i][1] for k in ('extra','common'))-b['lost'][i][1]
