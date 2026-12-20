from decimal import Decimal
import re

from audit_c131 import HERE, lines, read


def test_printed():
    evidence=lines(read(HERE/'conflict605_01.jsonl',
                        'b6bada21ae2996bab605aa1f3021e250cf99f8f5a0d62e73ecc2cc280630fdd9'))
    for k,pin in evidence[0]['code'].items():
        read(HERE/k,pin)
    assert evidence[-1]['event']=='PASS' and evidence[-1]['supported']==196
    assert all(r['calls']==0 for r in evidence)
    doc=read(HERE/'S605_PAIR_REVIEW.md').decode()
    rows=[r.strip('|').split('|') for r in doc.splitlines() if r.startswith('| 20')]
    assert len(rows)==4
    for cols,row in zip(rows,[x for x in evidence if x['event']=='SIDE']):
        year=2015 if row['part']=='R1' else 2019
        assert int(cols[0].strip()[:4])==year
        assert cols[1].strip().startswith('U' if row['side']=='plus' else 'W')
        numbers=list(map(int,re.findall('[0-9]+','|'.join(cols[2:]).replace(' ',''))))
        assert numbers==[row['ready_side'],row['ready_side']-row['lost_final'],*row['rights'],*row['buys']]
    rows=[r.strip('|').split('|') for r in doc.splitlines() if re.match(r'^\| [ABC] \|',r)]
    results={x['part']:x['amounts'] for x in evidence if x['event']=='BENCHMARK'}
    assert len(rows)==6
    seen=set()
    for name,period,*numbers in rows:
        part={'2015–2018':'R1','2019–2021':'R2'}[period.strip()]
        key=name.strip()
        seen.add((part,key))
        m=results[part][key]
        assert Decimal(m['K'][0])<0<Decimal(results[part]['REF']['K'])
        assert len(numbers)==3
        for v,k in zip(numbers,('net','X','K')):
            assert Decimal(v.replace(',','.').replace('−','-'))==round(Decimal(m[k][1]),4)<0
    assert len(seen)==6
