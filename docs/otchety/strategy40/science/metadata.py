"""Fetch only public DOI metadata, never repository data or market inputs."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent


def works():
    for form in ('papers','reserve'):
        for path in sorted(HERE.glob('S[2356]/[0-9][0-9]/'+form+'.jsonl')):
            for n,line in enumerate(path.read_text().splitlines(),1):
                yield path.relative_to(HERE),n,json.loads(line)


def doi(row):
    found=re.fullmatch(r'https?://(?:dx[.])?doi[.]org/(10[.][0-9]{4,9}/[A-Za-z0-9._();:/%-]+)',
                       row['url'],flags=re.I)
    if found:
        return found[1].lower()


def manuscript(row):
    match=re.search(r'arxiv[.]org/(?:abs|pdf|html)/([0-9]{4}[.][0-9]{4,5})',row['locator'],re.I)
    if match:
        return '10.48550/arxiv.'+match[1]


def fetch(key):
    if key.startswith('10.48550/'):
        url='https://api.datacite.org/dois/'+quote(key,safe='/')
        with urlopen(url,timeout=12) as stream:
            data=json.load(stream)['data']['attributes']
        if data['doi'].lower()!=key:
            raise ValueError('DataCite mismatch')
        return dict(doi=key,title=data['titles'][0]['title'],
                    author=[r.get('familyName',r.get('name')) for r in data['creators']],
                    dates={'published':int(data['publicationYear'])},provider='DataCite',
                    retrieved=datetime.now(timezone.utc).isoformat()[:10])
    url='https://api.crossref.org/works/'+quote(key,safe='/')
    req=Request(url,headers={'User-Agent':'LiteratureReview/1.0'})
    with urlopen(req,timeout=10) as stream:
        m=json.load(stream)['message']
    if m['DOI'].lower()!=key:
        raise ValueError('DOI mismatch')
    return dict(doi=key,title=m['title'][0],author=[r.get('family',r.get('name')) for r in m.get('author',[])],
                dates={k:m[k]['date-parts'][0][0] for k in ('published-print','published-online',
                       'published','issued','posted') if k in m},
                retrieved=datetime.now(timezone.utc).isoformat()[:10])


def stored():
    return {r['doi']:r for path in (HERE/'crossref.jsonl',HERE/'datacite.jsonl')
            if path.exists() for r in map(json.loads,path.read_text().splitlines())}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    saved=stored()
    pending=sorted({s for _,_,r in works() for s in (doi(r),manuscript(r)) if s}-set(saved))
    print('known',len(saved),'pending',len(pending),flush=True)
    if not args.fetch:
        return
    for key in pending:
        try:
            v=fetch(key)
        except Exception as exc:
            print(key,str(exc)[:85],flush=True)
        else:
            filename='datacite.jsonl' if key.startswith('10.48550/') else 'crossref.jsonl'
            with (HERE/filename).open('a') as out:
                print(json.dumps(v,ensure_ascii=False,sort_keys=True),file=out)
        time.sleep(.45)


if __name__=='__main__':
    main()
