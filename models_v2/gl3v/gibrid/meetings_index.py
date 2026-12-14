"""Датированная опись уведомлений о собраниях без чтения прогнозов."""
import argparse
import hashlib
import json
import subprocess
import time

from .disclosure_index import inventory,BASE,fetch,ROOT as OLD
from .disclosure_pages import RAW as PREVIOUS,ISIN

ROOT = OLD.parent/'meetings'
RAW = PREVIOUS.parent/'meetings'
QUERIES = {'meet':'MEET','xmet':'XMET'}


def records(year):
    if year not in range(2014,2026):
        raise ValueError(year)
    out = {}
    folder = ROOT/'index'/str(year)
    for k in QUERIES:
        pages = sorted(folder.glob(f'{k}_*.json'))
        if not pages:
            raise ValueError('Нет страниц')
        last = 1
        for n,path in enumerate(pages,1):
            if path.stem!=f'{k}_{n:04d}':
                raise ValueError(path)
            index = json.loads(path.read_text())
            last = max(last,index['links_to'])
            for r in index['records']:
                if int(r['dt'][:4])!=year:
                    raise ValueError(r['dt'])
                if r['symbols'] or set(ISIN.values()).intersection(r['isin']):
                    if out.setdefault(r['id'],r)!=r:
                        raise ValueError('Конфликт версий')
        if last!=len(pages):
            raise ValueError('Неполная пагинация')
    return out


def file(year,key):
    name = f'{year}/{int(key)}.html'
    return PREVIOUS/name if (PREVIOUS/name).exists() else RAW/name


def collect(year):
    for k in QUERIES:
        inventory(year,k,ROOT,QUERIES)
    selected = records(year)
    rows = []
    for key in sorted(selected):
        path = file(year,key)
        if not path.exists():
            body = fetch(f'{BASE}{int(key)}/')
            if b'detail-news' not in body:
                raise ValueError(key)
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as f:
                f.write(body)
        rows.append(dict(**selected[key],sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    dest = ROOT/f'manifest_{year}.json'
    body = json.dumps(rows,ensure_ascii=False,indent=2)+'\n'
    if dest.exists():
        if dest.read_text()!=body:
            raise ValueError('Опись изменилась')
    else:
        with dest.open('x') as out:
            out.write(body)
    print(year,len(rows),'complete',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+',choices=range(2014,2026))
    for year in parser.parse_args().years:
        for i in range(3):
            try:
                collect(year)
                break
            except subprocess.CalledProcessError as e:
                if i==2 or e.returncode not in (6,7,28,52,56):
                    raise
                time.sleep(10*(i+1))
