"""Контроль выдачи по независимым страницам года без поисковой фразы."""
import argparse
import hashlib
import json

from .disclosure_index import BASE, ROOT, parse, fetch, KEYS


def index(year):
    if year not in range(2014,2026):
        raise ValueError(year)
    all_rows = {}
    for key in KEYS:
        paths = sorted((ROOT/'index'/str(year)).glob(f'{key}_*.json'))
        pages = [json.loads(p.read_text()) for p in paths]
        if not pages or max(g['links_to'] for g in pages)!=len(paths):
            raise ValueError(f'Нет конца {key} {year}')
        for i,(path,g) in enumerate(zip(paths,pages),1):
            if path.stem!=f'{key}_{i:04d}' or (i<len(paths) and len(g['records'])!=10):
                raise ValueError(path)
            for row in g['records']:
                if all_rows.setdefault(row['id'],row)!=row:
                    raise ValueError(row['id'])
    return all_rows


def control(year):
    rows = index(year)
    d = ROOT/'control'/str(year)
    d.mkdir(exist_ok=True,parents=True)
    def page(i):
        path = d/f'{i:05d}.json'
        if path.exists():
            return json.loads(path.read_text())
        url = BASE+f'?PAGEN_1={i}&y={year}'
        body = fetch(url)
        records,stop = parse(body,year,'')
        if not records:
            raise ValueError(url)
        result = dict(url=url,records=records,links_to=stop,sha256=hashlib.sha256(body).hexdigest())
        with path.open('x') as out:
            json.dump(result,out,ensure_ascii=False)
            out.write('\n')
        return result
    n = page(1)['links_to']
    sampled = sorted({1+round((n-1)*k/8) for k in range(9)})
    data = [r for i in sampled for r in page(i)['records']]
    required = [r for r in data if r['div'] or r['dvca']]
    missing = [r['id'] for r in required if r!=rows.get(r['id'])]
    print(year,len(rows),n,len(data),len(required),missing,flush=True)
    return missing


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('years',type=int,nargs='+')
    args = parser.parse_args()
    gap = [year for year in args.years if control(year)]
    if gap:
        raise ValueError(f'Нужна полная опись {gap}')
