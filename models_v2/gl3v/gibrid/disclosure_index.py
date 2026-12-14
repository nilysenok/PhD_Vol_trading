"""Опись публичных объявлений. Без чтения цен и оценочных таблиц."""
import argparse
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs,urlsplit,urlencode

from bs4 import BeautifulSoup

BASE = 'https://www.region-dk.ru/news/'
ROOT = Path(__file__).resolve().parents[3]/'docs/plany/gibrid/disclosure_g005'
KEYS = {'div':'дивиденд','dvca':'DVCA'}
PATTERNS = dict(AFLT='аэрофлот',ALRS='алроса',HYDR='русгидро|русгидр[оo]|гидроогк',
    IRAO='интер.?рао',LKOH='лукойл',LSRG='лср',MGNT='магнит',MOEX='московская.?биржа|мосбиржа|ммвб',
    MTLR='мечел',MTSS='мтс|мобильные.?телесистемы',NVTK='новатэк',OGKB='огк.?2|вторая.?генерирующая',
    PHOR='фосагро',RTKM='ростелеком',SBER='сбербанк',TATN='татнефть',VTBR='втб')


def fetch(url):
    if not url.startswith(BASE):
        raise ValueError(url)
    reply = subprocess.run(['curl','-fsS','--max-time','35',url],capture_output=True,check=True)
    time.sleep(.65)
    return reply.stdout


def parse(body,year,phrase):
    html = BeautifulSoup(body,'html.parser')
    links = html.select('a[href*=PAGEN]')
    pages = [int(p['PAGEN_1'][0]) for a in links
             for p in [parse_qs(urlsplit(a['href']).query)]
             if p.get('q',[''])==[phrase] and p.get('y')==[str(year)] and 'PAGEN_1' in p]
    records = []
    for item in html.select('.news-tab.active .news-column-item'):
        title = ' '.join(item.select_one('.news-column-item-title').stripped_strings)
        label = item.select_one('.news-column-item-date').get_text(strip=True)
        d = datetime.strptime(label,'%d.%m.%Y %H:%M:%S')
        url = item.select_one('a.item-link')['href']
        if not re.fullmatch(r'/news/[0-9]+/',url) or not d.year==year:
            raise ValueError('Не совпадает фильтр публикации')
        symbols = [s for s,name in PATTERNS.items() if re.search(name+'|'+s,title,re.I)]
        isins = sorted(set(re.findall(r'RU[A-Z0-9]{10}',title)))
        records.append(dict(dt=d.isoformat(),id=int(url.split('/')[2]),symbols=symbols,isin=isins,
                       title_sha=hashlib.sha256(title.encode()).hexdigest(),
                       div='дивиденд' in title.lower(),dvca='dvca' in title.lower()))
    if not records and (not html.select_one('form.news-search') or pages):
        raise ValueError('Нераспознанная лента')
    return records,max(pages or [1])


def inventory(year,key,root=ROOT,queries=KEYS):
    if year not in range(2014,2026):
        raise ValueError(year)
    folder = root/'index'/str(year)
    folder.mkdir(exist_ok=True,parents=True)
    stop = i = 1
    seen = set()
    end = None
    while i<=stop:
        params = dict(y=year,q=queries[key])
        if i>1:
            params = dict(PAGEN_1=i,**params)
        url = BASE+'?'+urlencode(params)
        path = folder/f'{key}_{i:04d}.json'
        if path.exists():
            obj = json.loads(path.read_text())
            if obj['url']!=url:
                raise ValueError('Запрос изменился')
        else:
            body = fetch(url)
            records,count = parse(body,year,queries[key])
            obj = dict(url=url,sha256=hashlib.sha256(body).hexdigest(),
                       links_to=count,records=records)
            with path.open('x') as out:
                json.dump(obj,out,ensure_ascii=False)
                out.write('\n')
        rows = obj['records']
        stop = max(stop,obj['links_to'])
        for r in rows:
            if r['id'] in seen or (end and end<r['dt']):
                raise ValueError(f'Проверить сортировку или повтор {year}/{key}/{i}')
            end = r['dt']
            seen.add(r['id'])
        if i<stop and not rows:
            raise ValueError('Пустая внутренняя страница')
        if i==1 or i%20==0 or i==stop:
            print(year,key,i,stop,len(seen),end,flush=True)
        i += 1


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+')
    args = parser.parse_args()
    for year in args.years:
        for key in KEYS:
            inventory(year,key)
