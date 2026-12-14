"""Локальное сохранение подтверждающих документов без чтения оценок."""
import argparse
import hashlib
import json
from pathlib import Path

from .disclosure_index import BASE,ROOT,fetch

ISIN = dict(AFLT='RU0009062285',ALRS='RU0007252813',HYDR='RU000A0JPKH7',
            IRAO='RU000A0JPNM1',LKOH='RU0009024277',LSRG='RU000A0JPFP0',
            MGNT='RU000A0JKQU8',MOEX='RU000A0JR4A1',MTLR='RU000A0DKXV5',
            MTSS='RU0007775219',NVTK='RU000A0DKVS5',OGKB='RU000A0JNG55',
            PHOR='RU000A0JRKT8',RTKM='RU0008943394',SBER='RU0009029540',
            TATN='RU0009033591',VTBR='RU000A0JP5V6')
RAW = Path(__file__).resolve().parents[3]/'data/regen/gl3v_gibrid/disclosure_g005'


def records(year):
    if year not in range(2014,2026):
        raise ValueError(year)
    out = {}
    folder = ROOT/'index'/str(year)
    for path in sorted(folder.glob('*.json')):
        for r in json.loads(path.read_text())['records']:
            if int(r['dt'][:4])!=year:
                raise ValueError('Нарушена дата')
            if r['symbols'] or set(ISIN.values()).intersection(r['isin']):
                if out.setdefault(r['id'],r)!=r:
                    raise ValueError(f'Конфликт версий {r["id"]}')
    return out


def download(year):
    selected = records(year)
    d = RAW/str(year)
    d.mkdir(exist_ok=True,parents=True)
    for j,key in enumerate(sorted(selected),1):
        path = d/f'{key}.html'
        if not path.exists():
            body = fetch(f'{BASE}{int(key)}/')
            if b'detail-news' not in body:
                raise ValueError(f'Не распознано {key}')
            with path.open('xb') as f:
                f.write(body)
        if j==1 or j%20==0 or j==len(selected):
            print(year,j,len(selected),key,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+')
    args = parser.parse_args()
    for year in args.years:
        download(year)
