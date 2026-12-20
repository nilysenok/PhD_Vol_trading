"""Recheck JOINT05 against the recorded review, with no reads of the source tables."""
from joint import HERE,S5,read,decode,endpoint,D,RATIO
import re


def verify():
    receipt='c4cd09439078a39444ae849f941d527007a42a4c316dbd95560344dd1b8c47c5'
    h,x,y,b=map(decode,read(HERE/'joint05_01.jsonl',receipt).splitlines())
    assert h['event']=='START' and all(h[k]==v for k,v in endpoint().items())
    assert all(r['calls']==0 for r in (h,x,y,b))
    assert b['event']=='SUCCESS' and x['v']=='04' and y['v']=='05'
    assert b['checks']==3128 and b['files']==11 and D(b['error'])<=D('2.2e-15')
    assert sum(pair[1] for z in (x,y) for pair in z['metadata'].values())==9227
    assert x['books']['E_REF']==y['books']['E_REF']
    doc=(S5/'JOINT05.md').read_text()
    links=re.findall(r'\]\(([^)]+)\)',doc)
    assert all((S5/l).is_file() for l in links)
    rows=[r.strip('|').split('|') for r in doc.splitlines() if r.startswith(('| 04 ','| 05 '))]
    assert len(rows)==18
    numeric=counts=0

    def compare(line,expected):
        nonlocal numeric,counts
        assert len(line)==len(expected)
        for cell,raw in zip(line,expected):
            value=cell.strip()
            if isinstance(raw,list):
                assert '/'.join(map(str,raw))==value
                counts+=2
            else:
                q=D(value.replace('−','-').replace(',','.').replace(' ',''))
                assert q==D(raw).quantize(q),(q,raw)
                numeric+=1

    for j,z in enumerate([x,y]):
        for i,k in enumerate('ABC'):
            data=z['books'][k]
            full=z['books']['E_'+k]
            part=z['comparison'][k]
            n=j*3+i
            broad=part['wide']['R']
            evening=part['evening']['R']
            pair=k+'−'+part['control']
            for row,tag in [(n,pair),(n+6,k),(n+12,'E_'+k)]:
                assert rows[row][0].strip()==z['v']+' '+tag
            compare(rows[n][1:],[part['avoided'],broad['gross'],-D(broad['fee']),broad['net'],
                                  broad['xs'],broad['k'],part['wins']['year'],part['wins']['t']])
            assert data['trades']==data['sold'] and abs(D(data['cost'])-10)<D('1e-12')
            assert data['wins_year']==0
            limit=(D(evening['fee'])+D(evening['rf']))*RATIO/100/data['trades']
            compare(rows[n+6][1:],[data[f] for f in ('trades','exposure','gross','net','unit','required')]+
                    [limit,D(data['required'])-D(data['unit'])])
            compare(rows[n+12][1:],[full[f] for f in ('sh','annual','dd','days','w5')]+
                    [evening[f] for f in ('net','xs','k')]+[part['policy']['5']])
            assert all(D(q)>0 for q in part['policy'].values())
            for p in ('R1','R2','R'):
                for field in ('net','xs','k'):
                    assert D(part['evening'][p][field])<0<D(part['wide'][p][field])
    print('PASS',numeric,'чисел,',counts,'счётчиков,',len(links),'ссылок')


if __name__=='__main__':
    if not __debug__:
        raise ValueError('enable assertions')
    verify()
