"""Bounded HTTP metadata audit, never retrieves GRIB or starts a data order."""
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
LIMIT = 131072
COLLECTION = 'https://ecds.ecmwf.int/api/catalogue/v1/collections/tigge-forecasts'
LOST = ('https://confluence.ecmwf.int/download/attachments/192923433/'
        '105693_lost-cf_sfc.txt?api=v2&modificationDate=1779791627804&version=1')


def request(url, method='GET'):
    record = dict(url=url, method=method, observed_at=datetime.now(timezone.utc).isoformat())
    body = b''
    try:
        response = urlopen(Request(url, method=method), timeout=15)
    except HTTPError as error:
        response = error
    except Exception as error:
        return dict(record, status=None, error=f'{type(error).__name__}: {error}'), body
    with response:
        record.update(status=response.code, final_url=response.geturl(),
                      headers={k.lower(): v for k, v in response.headers.items()
                               if k.lower() in {'content-length', 'content-type', 'last-modified',
                                                'etag', 'date', 'server', 'location'}})
        if method == 'GET':
            ctype = response.headers.get('Content-Type', '')
            if not any(x in ctype for x in ('json', 'text', 'html')):
                raise ValueError(f'not metadata: {ctype}')
            body = response.read(LIMIT + 1)
            if len(body) > LIMIT:
                raise ValueError('metadata body exceeds limit')
            record.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    return record, body


def main():
    audit, raw = request(COLLECTION)
    catalogue = json.loads(raw)
    (ROOT / 'collection.json').write_bytes(raw)
    requests = [audit]
    links = {x['rel']: x['href'] for x in catalogue['links']}
    for key in ('form', 'constraints'):
        head, _ = request(links[key], 'HEAD')
        requests.append(head)
        size = int(head.get('headers', {}).get('content-length', LIMIT + 1))
        if size <= LIMIT:
            record, body = request(links[key])
            requests.append(record)
            (ROOT / f'{key}.json').write_bytes(body)
    lost_request, lost_raw = request(LOST)
    requests.append(lost_request)
    (ROOT / 'lost-cf_sfc.txt').write_bytes(lost_raw)
    lost = set(lost_raw.decode().split())
    dates = [f'{year}-{month}-15' for year in range(2014, 2019) for month in ('01', '07')]

    def one(date):
        query = urlencode(dict(**{'class': 'ti'}, origin='ecmf', expver='prod',
                               date=date, time='00', type='pf', levtype='sfc', param='167', step='240'))
        record, body = request('https://apps.ecmwf.int/mars-catalogue/?' + query)
        text = body.decode(errors='replace').lower()
        record.update(requested_date=date, login_text='log in' in text or 'login' in text,
                      migration_text='migrat' in text,
                      release_proven=False, first_delivery_proven=False)
        row = dict(date=date, cycle='00', provider='ecmf', type='pf', param='167', step='240',
                   http_status=record.get('status'), response_bytes=len(body),
                   cf_lost_list=date.replace('-', '') + '.00' in lost,
                   pf_record_proven=False, first_delivery_proven=False,
                   note='HTTP catalogue response does not prove a matching original GRIB record')
        return record, row

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(one, dates))
    requests += [record for record, _ in results]
    with (ROOT / 'pilot.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0][1]))
        writer.writeheader()
        writer.writerows(row for _, row in results)
    (ROOT / 'http.json').write_text(json.dumps(requests, ensure_ascii=False, indent=2))
    result = dict(requested_dates=dates, requested_records=10,
                  proven_original_records=0, proven_first_delivery=0,
                  gate_G3='FAIL: no historical upper bound on delivery of original content',
                  gate_G1='INCOMPLETE: metadata only, no original-message headers',
                  gate_G2='INCOMPLETE: catalogue routes do not establish original records',
                  grib_downloads=0, data_orders=0,
                  metadata_get_bytes=sum(r.get('bytes', 0) for r in requests),
                  constraints_head_bytes=next(int(r['headers'].get('content-length', 0))
                                              for r in requests if r['url'] == links['constraints']
                                              and r['method'] == 'HEAD'),
                  constraints_downloaded=False,
                  catalogue_login_responses=sum(r.get('login_text', False) for r in requests),
                  cf_pilot_dates_in_lost_list=[row['date'] for _, row in results if row['cf_lost_list']],
                  pf_missing_proven=False, stac_published=catalogue['published'],
                  stac_published_meaning='catalogue publication, not historic forecast delivery')
    (ROOT / 'RESULT.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, ensure_ascii=False))


def check():
    records = json.loads((ROOT / 'http.json').read_text())
    result = json.loads((ROOT / 'RESULT.json').read_text())
    rows = list(csv.DictReader((ROOT / 'pilot.csv').open()))
    assert len(rows) == 10
    assert result['metadata_get_bytes'] == sum(r.get('bytes', 0) for r in records)
    assert result['proven_first_delivery'] == result['proven_original_records'] == 0
    assert result['grib_downloads'] == result['data_orders'] == 0
    assert result['gate_G3'].startswith('FAIL')
    for key, name in [('collections/tigge-forecasts', 'collection.json'),
                      ('/form_', 'form.json'), ('105693_lost-cf_sfc.txt', 'lost-cf_sfc.txt')]:
        data = (ROOT / name).read_bytes()
        matches = [r for r in records if key in r['url'] and r['method'] == 'GET']
        assert any(r.get('sha256') == hashlib.sha256(data).hexdigest() for r in matches)
    assert sum(r.get('login_text', False) for r in records) == 10
    lost = set((ROOT / 'lost-cf_sfc.txt').read_text().split())
    expected = [r['date'] for r in rows if r['date'].replace('-', '') + '.00' in lost]
    assert expected == result['cf_pilot_dates_in_lost_list']
    print('PASS: 10 catalogue responses, metadata hashes, byte ledger, FAIL gate preserved')


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
