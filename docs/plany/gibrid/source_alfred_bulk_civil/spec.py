"""Frozen date-only full-bulk contract. No network or quoted values."""
from datetime import date,timedelta
from hashlib import sha256
import csv
import json
from pathlib import Path
from urllib.parse import urlencode,urlsplit,unquote,parse_qsl

ROOT=Path(__file__).resolve().parent
PLAN=ROOT.parent/'source_alfred_bulk_civil_plan'
FORM_CAP,ZIP_CAP,REDIRECT_CAP,UNZIP_CAP=500000,512000,16384,5000000
FORM_RESERVE,BATCH_RESERVE=FORM_CAP+1,ZIP_CAP+REDIRECT_CAP+2
TOTAL_CAP,REQUEST_CAP=15794810,58
SERIES=('VIXCLS','VXVCLS')


def url(series):
    assert series in SERIES
    return 'https://alfred.stlouisfed.org/series/downloaddata?seid='+series


def batches():
    metadata=json.loads((PLAN/'manifest.json').read_text())
    for name in ('BATCHES.csv','KEYS.csv'):
        assert sha256((PLAN/name).read_bytes()).hexdigest()==metadata['artifacts'][name]
    with (PLAN/'BATCHES.csv').open() as stream: rows=list(csv.DictReader(stream))
    assert len(rows)==28 and {r['series'] for r in rows}==set(SERIES)
    for row in rows:
        ds=row['vintages'].split()
        assert len(ds)==len(set(ds))==int(row['vintage_count']) and len(ds) in (3,128) and ds==sorted(ds)
        assert row['obs_start']==str(date.fromisoformat(ds[0])-timedelta(days=21)) and row['obs_end']==ds[-1]
        assert row['batch_id']==f"{row['series']}_C{int(row['batch']):02d}"
    validate_rows(rows)
    return rows


def validate_rows(rows):
    assert len(rows)==28 and {r['series'] for r in rows}==set(SERIES)
    keys=[(r['series'],d) for r in rows for d in r['vintages'].split()]
    assert len(keys)==len(set(keys))==3334
    dates=[]
    for series in SERIES:
        group=[r for r in rows if r['series']==series]
        assert {int(r['batch']) for r in group}==set(range(1,15))
        ds=sorted(d for r in group for d in r['vintages'].split())
        assert len(ds)==1667 and ds==[str(date(2014,6,7)+timedelta(days=k)) for k in range(1667)]
        assert sorted(len(r['vintages'].split()) for r in group)==[3]+[128]*13
        dates.append(ds)
    assert dates[0]==dates[1]


def payload(row):
    return urlencode({'form[units]':'lin','form[obs_start_date]':row['obs_start'],
        'form[obs_end_date]':row['obs_end'],'form[entered_vintage_dates]':row['vintages'],
        'form[file_type]':'2','form[file_format]':'csv','form[download_data]':''}).encode()


def artifact_allowed(target,series):
    a,b=urlsplit(url(series)),urlsplit(target)
    if (a.scheme,a.netloc)!=(b.scheme,b.netloc) or b.username or b.password or b.fragment or target==url(series): return False
    p=unquote(b.path).lower(); blocked=('save','publish','create','update','delete','login','logout','auth')
    if '%' in p or any(w in segment for segment in p.split('/') for w in blocked): return False
    for k,v in parse_qsl(b.query,keep_blank_values=True):
        k,v=unquote(k).lower(),unquote(v).lower()
        if any(w in k for w in blocked) or (k in ('action','operation','op','mode','do','task','command','cmd') and any(w in v for w in blocked)): return False
    return True
