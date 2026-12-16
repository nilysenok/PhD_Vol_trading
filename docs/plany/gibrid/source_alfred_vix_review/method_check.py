"""Independent frozen-document and date-only dense-plan verification, no network."""
from pathlib import Path
from datetime import date, datetime, timedelta
from bs4 import BeautifulSoup
from pypdf import PdfReader
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent/'source_alfred_vix_method'
PILOT = HERE.parent/'source_alfred_vix_pilot'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def html(p):
    s = BeautifulSoup(p.read_bytes(), 'html.parser')
    for node in s(['script', 'style']): node.decompose()
    return ' '.join(s.stripped_strings)

def safe(x):
    if isinstance(x, dict):
        assert not any(k.lower() in ('set-cookie', 'set-cookie2') for k in x)
        for v in x.values(): safe(v)
    elif isinstance(x, list):
        for v in x: safe(v)

def verify():
    names = ['manifest.json','manifest_remaining2.json','manifest_vix_retry.json']
    records = [r for f in names for r in json.loads((SRC/f).read_text())['records']]
    urls = ['https://alfred.stlouisfed.org/series?seid=VIXCLS',
            'https://alfred.stlouisfed.org/series?seid=VXVCLS',
            'https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf']
    assert len(records) == 4
    for r, url in zip(records, urls + [urls[0]]):
        assert r['requested_url'] == r['final_url'] == url
        p = SRC/r['body']; assert sha(p) == r['sha256'] and p.stat().st_size == r['bytes']
        safe(r)
        assert datetime.fromisoformat(r['started_utc']) <= datetime.fromisoformat(r['received_utc'])
    failed, vxv, pdf, vix = records
    assert failed['status'] == 502 and not failed['transport_pass']
    assert all(r['status'] == 200 and r['transport_pass'] for r in (vxv, pdf, vix))
    assert all('text/html' in r['content_type'].lower() for r in (failed, vxv, vix))
    assert 'application/pdf' in pdf['content_type'].lower()
    assert vix['attempt_number'] == 2 and vix['previous_failure_sha256'] == failed['sha256']
    assert (datetime.fromisoformat(vix['started_utc'])-datetime.fromisoformat(failed['received_utc'])).total_seconds() >= 60
    x = html(SRC/vix['body']); y = html(SRC/vxv['body'])
    for phrase in ('Percent 2010-11-22 2014-04-16', 'Index 2014-04-17', 'Daily, Close 2010-11-22'):
        assert phrase in x
    for phrase in ('CBOE S&P 500 3-Month Volatility Index', 'Units Index 2014-04-17', 'Frequency Daily, Close 2014-04-17', 'Not Seasonally Adjusted 2014-04-17'):
        assert phrase in y
    p = SRC/pdf['body']; assert p.read_bytes().startswith(b'%PDF-')
    with p.open('rb') as stream:
        reader = PdfReader(stream); assert len(reader.pages) == 1
        text = ' '.join(reader.pages[0].extract_text().split())
    for phrase in ('September 22, 2014','October 6, 2014','30-day expected volatility','SPX Weeklys'):
        assert phrase in text
    m = json.loads((SRC/'dense_plan_metadata.json').read_text())
    origin_source = Path(m['origin_source'])
    assert sha(origin_source) == m['origin_source_sha256'] and m['extracted_fields'] == ['origin']
    origins = sorted({r['origin'] for r in json.loads(origin_source.read_text())})
    with (SRC/'DENSE_ORIGINS.csv').open() as f:
        assert list(csv.DictReader(f)) == [dict(origin=s) for s in origins]
    with (SRC/'DENSE_REQUESTS.csv').open() as f: rows = list(csv.DictReader(f))
    accepted = [r for r in json.loads((PILOT/'manifest_first_pair.json').read_text())['records'] if r['series']=='VIXCLS']
    accepted += json.loads((PILOT/'manifest_remaining8.json').read_text())['records']
    approved = {(r['series'],r['vintage']):r for r in accepted}
    expected = []
    for origin in origins:
        d = date.fromisoformat(origin)-timedelta(days=2)
        for series in ('VIXCLS','VXVCLS'):
            r = approved.get((series,str(d)))
            expected.append(dict(origin=origin,series=series,vintage=str(d),cosd=str(d-timedelta(days=21)),coed=str(d),action='REUSE_VERIFIED_EXACT' if r else 'PROPOSED_NEW_REQUEST',reuse_sha256=r['sha256'] if r else '',reuse_body=str(PILOT/r['body']) if r else ''))
    assert rows == expected and len(rows) == 2304 and len(origins) == 1152
    assert (origins[0], origins[-1]) == ('2014-06-09','2018-12-29')
    assert sum(r['action']=='REUSE_VERIFIED_EXACT' for r in rows) == 2
    assert sha(SRC/'DENSE_REQUESTS.csv') == m['request_plan_sha256']
    assert sha(SRC/'DENSE_ORIGINS.csv') == m['origins_sha256']
    for r in rows:
        if r['reuse_body']: assert sha(Path(r['reuse_body'])) == r['reuse_sha256']
    for line in (SRC/'FILES_PUBLIC.txt').read_text().splitlines():
        p = Path(line); assert 'local_headers' not in p.parts
        q = p if p.exists() else SRC/p
        if q.suffix == '.json': safe(json.loads(q.read_text()))
    names += ['METHOD_SUPPLEMENT.md','DENSE_PLAN.md','dense_plan_metadata.json','DENSE_ORIGINS.csv','DENSE_REQUESTS.csv','prepare_dense_plan.py','FILES_PUBLIC.txt']
    return dict(passed=True, requests=4, bytes=sum(r['bytes'] for r in records), official_bodies=3,
                metadata_history_authenticated=True, historical_publication_proven=False,
                dense_plan_origins=1152, dense_plan_keys=2304, proposed_new_requests=2302,
                code_preparation_only=True, collection_started_by_review=False,
                source_model_admission=False, predictor_admission=False,
                sha256={n:sha(SRC/n) for n in names})

if __name__ == '__main__':
    got=verify(); p=HERE/'method_validation.json'
    if '--check' in sys.argv: assert got==json.loads(p.read_text())
    else: p.write_text(json.dumps(got,indent=2)+'\n')
    print('PASS: retrospective method bodies and proposed date-only plan; no collection/model admission')
