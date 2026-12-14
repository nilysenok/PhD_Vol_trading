"""Independent interval expansion of VERSIONS, no daily forward lookup."""
from collections import defaultdict
from datetime import datetime,date,timedelta
import csv
import hashlib
import json
from pathlib import Path
import meetings_parser as parser

FIELDS=['date','ticker','plan','isin','ref','code','id','known']


def chronology(rows):
    groups=defaultdict(list);seen=set();conflicts=[]
    for r in rows:
        if r['code'] not in ('MEET','XMET') or not r['ticker'] or not r['isin']:continue
        assert r['ref'],'Target security without event reference'
        publication=datetime.fromisoformat(r['time']);assert 2014<=publication.year<=2025
        assert r['known']==(publication.date()+timedelta(days=1)).isoformat()
        key=int(r['id']),r['ticker'],r['isin'];assert key not in seen;seen.add(key)
        groups[r['isin'],r['ref']].append(r)
    for key,versions in groups.items():
        versions.sort(key=lambda r:(r['time'],int(r['id'])))
        same_time=defaultdict(list)
        for r in versions:same_time[r['time']].append(r)
        for time,items in same_time.items():
            signatures={(r['ticker'],r['plan'],r['fact'],r['status'],r['cancel'],r['code']) for r in items}
            if len(signatures)>1:conflicts.append(dict(isin=key[0],ref=key[1],time=time,versions=items))
    return groups,conflicts


def calendar(rows,start='2014-01-01',end='2026-02-03'):
    first=date.fromisoformat(start);last=date.fromisoformat(end)
    groups,conflicts=chronology(rows)
    if conflicts:raise ValueError(('Conflicting publications at exact timestamp',conflicts))
    chosen={}
    for versions in groups.values():
        for j,r in enumerate(versions):
            if r['status']!='plan' or r['cancel']=='1' or not r['plan']:continue
            left=max(first,date.fromisoformat(r['known']));right=min(last,date.fromisoformat(r['plan']))
            if j+1<len(versions):right=min(right,date.fromisoformat(versions[j+1]['known'])-timedelta(days=1))
            current=left
            while current<=right:
                key=current.isoformat(),r['ticker'],r['plan'];rank=r['time'],int(r['id'])
                prior=chosen.get(key)
                if prior is None or rank>prior[0]:chosen[key]=(rank,dict(date=key[0],**{k:r[k] for k in FIELDS[1:]}))
                current+=timedelta(days=1)
    return [chosen[key][1] for key in sorted(chosen)]


def load():
    rows=[];provenance=[]
    for year in range(2014,2026):
        check=json.loads((parser.OUT/f'meetings_CHECK_{year}.json').read_text());assert check['status']=='PASS'
        for name,field in [(f'manifest_{year}.json','manifest_sha256'),(f'READ_{year}.csv','READ_sha256')]:
            path=parser.DOC/name;assert hashlib.sha256(path.read_bytes()).hexdigest()==check[field],(year,'source changed after audit')
            provenance.append(dict(path=str(path.relative_to(parser.ROOT)),sha256=check[field]))
        if check['READ_rows']:
            path=parser.OUT/f'meetings_INDEPENDENT_{year}.csv';part=list(csv.DictReader(path.open()));assert len(part)==check['READ_rows']
            rows.extend(part);provenance.append(dict(path=str(path.relative_to(parser.ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows,provenance


def audit(build_only=False):
    rows,provenance=load();_,conflicts=chronology(rows)
    (parser.OUT/'meetings_ACTIVE_TIME_CONFLICTS.json').write_text(json.dumps(conflicts,ensure_ascii=False,indent=2)+'\n')
    result=calendar(rows);output=parser.OUT/'meetings_ACTIVE_INDEPENDENT.csv'
    with output.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(result)
    for r in result:assert r['known']<=r['date']<=r['plan']
    assert len({(r['date'],r['ticker'],r['plan']) for r in result})==len(result)
    if not build_only:
        actual=list(csv.DictReader((parser.DOC/'ACTIVE.csv').open()))
        assert len(actual)==len(result),(len(actual),len(result))
        for j,(expected,stored) in enumerate(zip(result,actual)):
            for k in FIELDS:assert expected[k]==stored[k],(j,k,expected,stored)
    report=dict(status='BUILT_AWAIT_AUTHOR' if build_only else 'PASS',source_rows=len(rows),calendar_rows=len(result),
        fields_compared=0 if build_only else len(result)*len(FIELDS),date_start='2014-01-01',date_end='2026-02-03',
        exact_timestamp_conflicts=len(conflicts),versions_sha256=hashlib.sha256((parser.DOC/'VERSIONS.md').read_bytes()).hexdigest(),checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),author_sha256='' if build_only else hashlib.sha256((parser.DOC/'ACTIVE.csv').read_bytes()).hexdigest(),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),source_sha256=provenance,
        no_predictions=True,method='interval expansion by ISIN/ref, latest time/id representative per date,ticker,plan')
    (parser.OUT/'meetings_ACTIVE_CHECK.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},ensure_ascii=False))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--build-only',action='store_true');args=cli.parse_args();audit(args.build_only)
