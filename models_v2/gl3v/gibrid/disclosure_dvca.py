"""Действия DVCA с разделением выпусков, обновлений и отмен."""
import argparse
import hashlib
import re

import pandas as pd
from bs4 import BeautifulSoup

from .disclosure_read import ROOT,RAW,ISIN,read_date
from .disclosure_control import index

BY_ISIN = {v:k for k,v in ISIN.items()}


def cancelled(text):
    if re.search(r'сообщение об отмене корпоративного действия.{0,90}считать недействительным',text,re.I):
        if not text.startswith('CS311'):
            raise ValueError('Неоднозначный статус отмены')
        return False
    return bool(re.search(r'^CS391\b|об отмене корпоративного действия|Код причины отмены',text,re.I))


def extract(body,source):
    if hashlib.sha256(body).hexdigest()!=source.sha256 or source.published!=source.time[:10]:
        raise ValueError(f'Нет сверки даты или тела {source.id}')
    root = BeautifulSoup(body,'html.parser').select_one('.detail-news')
    text = ' '.join(root.get_text(' ',strip=True).split())
    items = [[' '.join(c.get_text(' ',strip=True).split()) for c in r.find_all(['td','th'],recursive=False)]
             for r in root.select('tr')]
    fields = {a[0]:a[1] for a in items if len(a)==2}
    record = read_date(fields.get('Дата фиксации',fields.get('Дата и время фиксации списка','')))
    issued = set()
    for r in items:
        if len(r)<6 or 'акции обыкновенные' not in r:
            continue
        if r[3]=='акции обыкновенные':
            isin,_,code = r[4].partition(' / ')
        elif r[4]=='акции обыкновенные' and len(r)>6:
            isin,code = r[6],r[5]
        else:
            continue
        if isin in BY_ISIN and not code.endswith('/DR'):
            issued.add((isin,code))
    fn = re.search(r'Функция сообщения:\s*(.*?)\s+(?:Предыдущее|Отправитель|Референс)',text)
    status = re.search(r'Статус обработки:\s*(.*?)\s+(?:Статус|Тип|Реквизиты|Дата)',text)
    cancel = cancelled(text)
    for isin,code in sorted(issued):
        amount,currency,active = [],[],False
        for r in items:
            if len(r)!=2:
                continue
            if r[0]=='Депозитарный код выпуска':
                active = r[1]==code
            elif active and r[0].startswith('Размер дивидендов на одну'):
                amount.append(r[1].replace(',','.'))
            elif active and r[0]=='Валюта платежа':
                currency.append(r[1])
        dps = amount[0] if len(amount)==1 else ''
        curr = currency[0] if len(currency)==1 else ''
        if dps and not re.fullmatch(r'\d+(?:\.\d+)?',dps):
            raise ValueError(source.id)
        yield dict(id=source.id,ref=source.ref,time=source.time,
                   known=(pd.Timestamp(source.published)+pd.Timedelta(days=1)).date().isoformat(),
                   ticker=BY_ISIN[isin],isin=isin,issue=code,record=record,dps=dps,currency=curr,
                   cancel=cancel,review=source.review,function=fn[1][:60] if fn else '',
                   status=status[1][:60] if status else '',url=source.url,sha256=source.sha256)


def table(year):
    inventory = index(year)
    d = pd.read_csv(ROOT/f'REGION_{year}.csv',dtype=str,keep_default_na=False)
    out = []
    for src in d.loc[d.code=='DVCA'].itertuples():
        if inventory[int(src.id)]['dt']!=src.time:
            raise ValueError(src.id)
        body = (RAW/f'{year}/{src.id}.html').read_bytes()
        out.extend(extract(body,src))
    f = pd.DataFrame(out).sort_values(['time','id'])
    if f.duplicated(['id','isin']).any():
        raise ValueError('Неоднозначный код выпуска')
    print(year,len(f),f.cancel.sum(),f.ref.nunique(),f.dps.eq('').sum(),flush=True)
    return f


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for year in args.years:
        path = ROOT/f'DVCA_{year}.csv'
        data = table(year)
        if args.check:
            if data.to_csv(index=False)!=path.read_text():
                raise ValueError(path)
        else:
            data.to_csv(path,index=False,mode='x')
