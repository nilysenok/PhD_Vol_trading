"""Дублирующая сверка отпечатков НКЦ и строк исторических сообщений."""
import csv
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import subprocess
from lxml import html

HERE=Path(__file__).parent
IDS=['1051','2101','2481','2800','3078','6707']
URL='https://www.nationalclearingcentre.ru/catalog/0701/'
with (HERE.parent/'sources/evidence.csv').open() as fp:
    hashes={row['archive']:row['normalized_sha256'] for row in csv.DictReader(fp)}
with (HERE/'../../sources/ncc/map.csv').open() as fp:
    refs=list(csv.DictReader(fp))


def norm(node):
    return ' '.join(' '.join(node.itertext()).split())


def page(i):
    assert i in IDS
    raw=subprocess.check_output(['curl','-q','--proto','=https','--max-time','15','--fail','--silent','--show-error',URL+i])
    root=html.fromstring(raw.decode('utf-8'))
    date=root.xpath("//span[@class='q-time']")[0]
    title=date.getparent().find('a')
    body=root.xpath("//div[@class='panel-body']")[0]
    stamp='\n'.join(map(norm,[date,title,body]))
    sha=sha256(stamp.encode()).hexdigest()
    print(i,norm(date),title.get('href'),sha==hashes[URL+i],body.xpath('.//a[contains(@href,"0701")]/@href'))
    with (HERE/'indexed.csv').open() as fp:
        indexed=[r for r in csv.DictReader(fp) if r['id']==i]
    matched=[]
    for table in body.xpath('.//table'):
        lines=[[norm(c) for c in r.xpath('./td|./th')] for r in table.xpath('.//tr')]
        if i=='2481' and not any('PHST' in line for line in lines):
            continue
        for line in lines:
            for j,r in enumerate(indexed):
                if r['ticker'] not in line:
                    continue
                rest=line[line.index(r['ticker'])+1:]
                numbers=r['values'].split()
                pct=[] if r['group']=='multiplier' else [n+'%' for n in numbers]
                if not all(n in rest for n in pct or numbers):
                    continue
                if i=='2481':
                    assert 'Действующие' in lines[0][-2] and 'Новые' in lines[0][-1]
                    assert '15.11.2016' in norm(body)
                    assert rest[-6:]==pct
                    pairs=list(zip(numbers[:3],numbers[3:]))
                else:
                    assert rest[:-1]==(pct or numbers)
                    assert rest[-1].replace(' ','').replace('.','') in [r['from']+'-'+r['to'],r['from'] if r['from']==r['to'] else '?']
                    if r['group']=='market':
                        assert lines[1]==['Текущее значение','Новое значение']*3
                        pairs=list(zip(numbers[::2],numbers[1::2]))
                if r['group']=='market' or (i=='2101' and r['group']=='1D'):
                    row,=[a for a in refs if a['ncc_id']==i and a['equity_match']==r['ticker']]
                    assert row['moex_url'].split('?')[0].endswith('/'+r['url'].split('?')[0])
                    stamp_b=datetime.strptime(r['date'],'%Y%m%d').date()
                    assert row['moex_display']==str(stamp_b)+'T'+r['time']
                    assert row['version_known']==row['eligible']=='no'
                    assert row['period']=='/'.join(str(datetime.strptime(r[k],'%d%m%Y').date()) if r[k]!='?' else '?' for k in ['from','to'])
                    if r['group']=='market':
                        assert row['market_floor_pct']==' '.join(a+'>'+b for a,b in pairs)
                matched.append(j)
    assert sorted(matched)==list(range(len(indexed)))
    print('matched',len(matched))
    return sha==hashes[URL+i]


if __name__=='__main__':
    assert all([page(i) for i in IDS])
