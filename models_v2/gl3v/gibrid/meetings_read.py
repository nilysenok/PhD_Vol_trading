"""Опись первичных полей собрания по состоянию документа. Без оценок."""
import argparse
import hashlib
import json
import re
from datetime import datetime,timedelta

from bs4 import BeautifulSoup
import pandas as pd

from .disclosure_read import read_date
from .meetings_index import ROOT,ISIN,file,records,BASE

SYMBOLS = {v:k for k,v in ISIN.items()}


def extract(body,meta):
    if hashlib.sha256(body).hexdigest()!=meta['sha256']:
        raise ValueError('Хеш документа')
    soup = BeautifulSoup(body,'html.parser')
    detail = soup.select_one('.detail-news')
    time = datetime.fromisoformat(meta['dt'])
    if read_date(soup.select_one('.post-date').get_text(' ',strip=True))!=time.date().isoformat():
        raise ValueError(f'Дата публикации {meta["id"]}')
    data = [[' '.join(c.get_text(' ',strip=True).split()) for c in row.find_all(['td','th'],recursive=False)]
            for row in detail.select('tr')]
    def field(name):
        vals = {r[1] for r in data if len(r)==2 and r[0]==name and r[1]}
        if len(vals)>1:
            raise ValueError((meta['id'],name))
        return next(iter(vals),'')
    code = field('Код типа корпоративного действия')
    ref = field('Референс корпоративного действия')
    papers = {r[6] for r in data if len(r)>=7 and r[6] in SYMBOLS and 'обыкновенн' in r[4].lower()
              and not r[5].upper().endswith('/DR')}
    for r in data:
        if len(r)>=6 and 'обыкновенн' in r[3].lower():
            match = re.fullmatch(r'(RU[A-Z0-9]{10})(?: */ *(.+))?',r[4])
            if match and match[1] in SYMBOLS and not (match[2] or '').upper().endswith('/DR'):
                papers.add(match[1])
    isin = next(iter(papers)) if len(papers)==1 else ''
    plan = read_date(field('Дата КД (план.)'))
    fact = read_date(field('Дата КД (факт.)'))
    prefix = ' '.join(detail.get_text(' ',strip=True).split())[:450]
    cancel = bool(re.search(r'^CS391\b|об отмене корпоративного действия|аннулировани[еи] корпоративного действия',
                            prefix,re.I))
    status = ('other' if code not in ('MEET','XMET') else 'security' if not isin else
              'missing_ref' if not ref else 'cancel' if cancel else 'fact' if fact else
              'plan' if plan else 'unknown')
    return dict(id=meta['id'],time=meta['dt'],known=(time.date()+timedelta(days=1)).isoformat(),
                ticker=SYMBOLS.get(isin,''),isin=isin,code=code,ref=ref,plan=plan,fact=fact,
                status=status,cancel=int(cancel),url=BASE+str(meta['id'])+'/',sha256=meta['sha256'])


def parse_year(year,check):
    src = records(year)
    manifest = json.loads((ROOT/f'manifest_{year}.json').read_text())
    if sorted(src)!=[r['id'] for r in manifest]:
        raise ValueError('Неполная опись')
    rows = []
    for m in manifest:
        if src[m['id']]!={k:v for k,v in m.items() if k!='sha256'}:
            raise ValueError('Изменение описи')
        rows.append(extract(file(year,m['id']).read_bytes(),m))
    table = pd.DataFrame(rows,columns='id time known ticker isin code ref plan fact status cancel url sha256'.split())
    path = ROOT/f'READ_{year}.csv'
    text = table.sort_values(['time','id']).to_csv(index=False)
    if check or path.exists():
        if text!=path.read_text():
            raise ValueError(path)
    else:
        with path.open('x') as out:
            out.write(text)
    print(year,len(table),table.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+',choices=range(2014,2026))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for year in args.years:
        parse_year(year,args.check)
