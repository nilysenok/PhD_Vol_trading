"""Offline completeness and SHA reconciliation, no HTTP calls."""
import csv
import json
from datetime import datetime
from pathlib import Path
import re

def load(filename):
    with Path(filename).open() as f:
        return list(csv.DictReader(f))

def main():
    rows=load('S13_inventory.csv')
    keys=[f'{y}Q{q}' for y in range(2019,2013,-1) for q in range(4,0,-1)]
    assert [r['slot'] for r in rows]==keys
    for row in rows:
        year,q=row['slot'].split('Q')
        c=year[2:]+'0'+q
        assert row['url']==f'https://www.dallasfed.org/-/media/Documents/research/surveys/des/{year}/{c}/des{c}.pdf'
    assert [r['status'] for r in rows[16:]]==['404','ConnectionError']+['not_checked']*6
    assert all(not r['sha'] for r in rows[16:])
    found=rows[:16]
    assert len(set(r['sha'] for r in found))==16
    assert all(re.fullmatch('[a-f0-9]{64}',r['sha']) and int(r['pages'])>0 for r in found)
    print('slots',len(rows),'observed PDF',len(found),'pages',sum(int(r['pages']) for r in found))
    headers=load('S13_headers.csv')
    assert [(r['slot'],r['sha']) for r in headers]==[(r['slot'],r['sha']) for r in found[:2]]
    other=[json.loads(line) for line in Path('S13_independent.jsonl').read_text().splitlines()]
    assert len(other)==2
    for r,a in zip(headers,other):
        assert r['slot']==a['slot'] and r['sha']==a['sha'] and a['admitted'] is False
        assert a['release_dates']==([datetime.strptime(r['date'],'%B %d, %Y').date().isoformat()] if r['date'] else [])
    for r in headers:
        assert r['status'] in {'ambiguous','dated'}
        assert r['status']=='dated' or not any(r[k] for k in ('survey_dates','next_release','uncertainty','wti','revision'))
    for field in ('date','quar','pdf_title','survey_dates','next_release','wti','uncertainty','revision'):
        print(field, [r['slot'] for r in headers if r[field]])
    print('PASS local checks only')

if __name__=='__main__':
    main()
