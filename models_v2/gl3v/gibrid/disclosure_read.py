"""Датированная опись. Не использует данные о фактических выплатах."""
import argparse
import hashlib
import json
import re
from datetime import date

import pandas as pd
from bs4 import BeautifulSoup

from .disclosure_pages import RAW,ROOT,BASE,ISIN,records

MONTHS = 'января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()


def read_date(s):
    m = re.search(r'(\d{1,2})\s+([а-я]+)\s+(\d{4})',s.lower())
    if not m or m[2] not in MONTHS:
        return ''
    return date(int(m[3]),MONTHS.index(m[2])+1,int(m[1])).isoformat()


def parse(row,body):
    soup = BeautifulSoup(body,'html.parser')
    detail = soup.select_one('.detail-news')
    text = ' '.join(detail.get_text(' ',strip=True).split())
    labels = [[' '.join(c.get_text(' ',strip=True).split()) for c in tr.find_all(['td','th'],recursive=False)]
              for tr in detail.select('tr')]
    info = {cells[0]:cells[1] for cells in labels if len(cells)==2}
    post = soup.select_one('.post-date')
    published = read_date(post.get_text(' ',strip=True)) if post else ''
    paper = [(t,isin,r[5]) for t,isin in ISIN.items() for r in labels
             if len(r)>=7 and r[6]==isin and 'обыкновенн' in r[4].lower()]
    code = info.get('Код типа корпоративного действия','')
    ref = info.get('Референс корпоративного действия','')
    fixed = read_date(info.get('Дата фиксации',''))
    tag = re.search('аннулир|отмен|исправлен|изменени|перенос|замен|отзыв',text,re.I)
    ticker,isin,depo = paper[0] if len(paper)==1 else ('','','')
    selected = False
    amount = []
    currency = []
    for r in labels:
        if len(r)==2 and r[0]=='Депозитарный код выпуска':
            selected = bool(depo and r[1]==depo)
        elif selected and len(r)==2:
            if r[0].startswith('Размер дивидендов на одну'):
                amount.append(r[1])
            if r[0]=='Валюта платежа':
                currency.append(r[1])
    dps = amount[0].replace(',','.') if len(amount)==1 else ''
    reasons = []
    if published!=row['dt'][:10]:
        reasons.append('date')
    if code!='DVCA':
        reasons.append('other')
    if not ticker:
        reasons.append('security')
    if not fixed or not ref:
        reasons.append('terms')
    if not re.fullmatch(r'\d+(?:\.\d+)?',dps) or currency!=['RUB']:
        reasons.append('cash')
    if tag:
        reasons.append('review')
    return dict(id=row['id'],time=row['dt'],published=published,code=code,ref=ref,
                ticker=ticker,isin=isin,issue=depo,record=fixed,dps=dps,currency='|'.join(currency),
                review=tag.group() if tag else '',flags='|'.join(reasons),
                url=BASE+str(row['id'])+'/',sha256=hashlib.sha256(body).hexdigest())


def tabulate(year):
    data = records(year)
    rows = []
    for key in sorted(data):
        path = RAW/f'{year}/{key}.html'
        rows.append(parse(data[key],path.read_bytes()))
    result = pd.DataFrame(rows)
    print(year,len(result),result.groupby(['code','flags']).size().to_dict(),flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for year in args.years:
        path = ROOT/f'REGION_{year}.csv'
        data = tabulate(year)
        if args.check:
            if data.to_csv(index=False)!=path.read_text():
                raise ValueError(f'Расхождение {year}')
        else:
            data.to_csv(path,index=False,mode='x')
