"""Independent offline pilot check. Quarantine/orphans are never numeric-parsed."""
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from urllib.parse import urlparse, parse_qs
from zoneinfo import ZoneInfo
import csv
import hashlib
import io
import json
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'source_alfred_vix_pilot'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def header(body, series, vintage):
    got = next(csv.reader(io.StringIO(body.decode('utf-8-sig'))), [])
    if got != ['observation_date', series + '_' + vintage.replace('-', '')]:
        raise ValueError('NO_VERIFIED_ASOF')

def no_cookie(x):
    if isinstance(x, dict):
        assert not any(k.lower() in ('set-cookie', 'set-cookie2') for k in x)
        for v in x.values(): no_cookie(v)
    elif isinstance(x, list):
        for v in x: no_cookie(v)

def verify():
    first = json.loads((SRC/'manifest_first_pair.json').read_text())
    rest = json.loads((SRC/'manifest_remaining8.json').read_text())
    stop = json.loads((SRC/'FIRST_STOP.json').read_text())
    verified = [x for x in first['records'] if x['series'] == 'VIXCLS'] + rest['records']
    assert len(verified) == 9 and rest['complete'] and not rest['stopped']
    points, stats, keys = {}, [], set()
    for r in verified:
        key = (r['series'], r['vintage']); assert key not in keys; keys.add(key)
        d = date.fromisoformat(r['vintage'])
        assert date.fromisoformat(r['earliest_origin']) == d + timedelta(days=2)
        bound = datetime.combine(d + timedelta(days=1), datetime.min.time(), timezone.utc) + timedelta(hours=12)
        assert bound.astimezone(ZoneInfo('Europe/Moscow')).date() < d + timedelta(days=2)
        for field in ('requested_url', 'final_url'):
            u = urlparse(r[field])
            assert (u.scheme, u.netloc, u.path) == ('https', 'alfred.stlouisfed.org', '/graph/alfredgraph.csv')
            assert parse_qs(u.query) == dict(id=[r['series']], vintage_date=[r['vintage']], cosd=[str(d-timedelta(days=21))], coed=[str(d)])
        p = SRC/r['body']; b = p.read_bytes()
        assert len(b) == r['bytes'] <= 8000 and sha(p) == r['sha256'] and r['status'] == 200
        header(b, *key)
        rows = list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))[1:]
        vals = {}
        for row in rows:
            assert len(row) == 2
            day = date.fromisoformat(row[0]); assert d-timedelta(days=21) <= day <= d and day not in vals
            val = None if row[1] in ('', '.', 'NA', 'NaN') else Decimal(row[1])
            assert val is None or val.is_finite() and val > 0
            vals[day] = val
        assert list(vals) == sorted(vals)
        known = [x for x in vals if vals[x] is not None]
        stats.append(dict(series=key[0], vintage=key[1], rows=len(vals), known=len(known), missing=len(vals)-len(known), age=(d+timedelta(days=2)-max(known)).days))
        points[key] = vals
    excluded = [x for x in stop['records'] if x['series'] != 'VIXCLS' or x['vintage'] != '2014-04-16']
    assert len(excluded) == 3 and sum(x['orphan'] for x in excluded) == 2
    for r in excluded:
        p = SRC/stop.get('quarantine_mapping', {}).get(r['body'], r['body'])
        assert sha(p) == r['sha256'] and p.stat().st_size == r['bytes']
        if not r['orphan']:
            try: header(p.read_bytes(), r['series'], r['vintage'])
            except ValueError: pass
            else: raise AssertionError('pre-first current fallback admitted')
    comparisons = 0
    for series in ('VIXCLS', 'VXVCLS'):
        for year in (2014, 2018):
            dates = sorted(k[1] for k in points if k[0] == series and k[1].startswith(str(year)))
            for a, b in zip(dates, dates[1:]):
                x, y = points[(series, a)], points[(series, b)]
                assert all(x[k] == y[k] for k in x.keys() & y.keys())
                comparisons += 1
    files = [Path(x) for x in (SRC/'FILES_PUBLIC.txt').read_text().splitlines() if x.strip()]
    for p in files:
        assert 'local_headers' not in p.parts
        q = p if p.exists() else SRC/p
        if q.suffix == '.json': no_cookie(json.loads(q.read_text()))
    for wrong in (b'observation_date,VXVCLS_20261216\nmalformed,SECRET_NOT_A_NUMBER\n', b'observation_date,VIXCLS_20180104\n'):
        try: header(wrong, 'VXVCLS', '2014-04-16')
        except ValueError: pass
        else: raise AssertionError('wrong-header mutation admitted')
    total = sum(r['bytes'] for r in verified + excluded)
    assert total == 3237 and len(keys) + len(excluded) == 12
    names = ['PLAN.md','METHOD.md','REPORT.md','FIRST_STOP.json','manifest_first_pair.json','manifest_remaining8.json','pilot_remaining8.py','check_verified.py','METHOD_EVIDENCE.md','FILES_PUBLIC.txt']
    return dict(passed=True, verdict='PASS_NINE_VERIFIED_SNAPSHOTS_ONLY', requests=12, verified=9, orphan=2, quarantined=1, bytes=total,
                overlap_comparisons=comparisons, stats=stats, source_model_admission=False,
                predictor_admission=False, network_requests=0,
                source_sha256={n:sha(SRC/n) for n in names})

if __name__ == '__main__':
    got = verify(); p = HERE/'validation.json'
    if '--check' in sys.argv: assert got == json.loads(p.read_text())
    else: p.write_text(json.dumps(got, indent=2)+'\n')
    print('PASS: offline bounded pilot only; no model admission')
