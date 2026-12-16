"""Independent exact-body and as-of metadata check, strictly offline."""
from pathlib import Path
import bisect,csv,json
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from check import SRC,OUT,inspect


def synthetic():
    zone=ZoneInfo('Europe/Moscow')
    early=datetime(2014,4,8,1,tzinfo=timezone.utc)
    late=datetime(2014,4,8,23,tzinfo=timezone.utc)
    origin=datetime(2014,4,9,9,tzinfo=zone)
    assert early.astimezone(zone).utcoffset()==timedelta(hours=4)
    assert early.astimezone(zone).date()<origin.date()
    assert not late.astimezone(zone).date()<origin.date()
    winter=datetime(2015,1,1,1,tzinfo=timezone.utc)
    assert winter.astimezone(zone).utcoffset()==timedelta(hours=3)
    assert not winter.astimezone(zone).date()<datetime(2015,1,1,9,tzinfo=zone).date()
    # UTC previous date is insufficient near Moscow midnight.
    boundary=datetime(2015,1,1,22,tzinfo=timezone.utc)
    assert not boundary.astimezone(zone).date()<datetime(2015,1,2,9,tzinfo=zone).date()


def main():
    synthetic()
    rows=json.loads((SRC/'cdx_0.txt').read_text())[1:]
    metas=json.loads((SRC/'versions.json').read_text())
    assert len(rows)==len(metas)==14
    records=[];tables=[]
    for cdx,m in zip(rows,metas):
        assert cdx[0]==m['capture_utc']
        mapped={**m,'body_sha1':m['sha1'],'cdx_sha1':cdx[-1]}
        if m['file']=='replay_first.csv':mapped['headers']=json.loads((SRC/'replay.json').read_text())['headers']
        r,t=inspect((SRC/m['file']).read_bytes(),mapped,cdx)
        assert r['rows']-len(r['missing_dates'])==m['rows']
        assert r['missing_dates']==m['missing_dates']
        assert r['first_date']==m['first'] and r['last_date']==m['last']
        assert m['duplicates']==0
        records.append(r);tables.append(t)
    revisions=[]
    for i in range(1,len(tables)):
        a,b=tables[i-1:i+1];common=a.keys()&b.keys()
        changed=[d for d in common if a[d]!=b[d] and a[d] is not None and b[d] is not None]
        filled=[d for d in common if a[d] is None and b[d] is not None]
        lost=[d for d in common if a[d] is not None and b[d] is None]
        revisions.append(dict(capture_utc=records[i]['capture_utc'],common=len(common),
                              changed=len(changed),filled_missing=list(map(str,sorted(filled))),
                              lost_valid=list(map(str,sorted(lost))),removed_dates=list(map(str,sorted(a.keys()-b.keys()))),
                              max_abs=max((abs(a[d]-b[d]) for d in changed),default=0)))
    captures=[datetime.fromisoformat(r['capture_utc']) for r in records]
    morning=datetime(2014,1,1,9,tzinfo=ZoneInfo('Europe/Moscow'));stop=datetime(2019,1,1,9,tzinfo=morning.tzinfo)
    coverage=[]
    while morning<stop:
        cutoff=morning.astimezone(timezone.utc)
        # Existing project contract is stricter than same-morning availability:
        # capture local date must be strictly earlier than origin local date.
        eligible=[k for k,c in enumerate(captures) if c.astimezone(morning.tzinfo).date()<morning.date()]
        j=eligible[-1] if eligible else -1
        capture=captures[j] if j>=0 else None
        last=datetime.fromisoformat(records[j]['last_date']).date() if j>=0 else None
        coverage.append(dict(morning_moscow=morning.isoformat(),cutoff_utc=cutoff.isoformat(),
                             capture_utc=capture.isoformat() if capture else None,
                             capture_age_hours=(cutoff-capture).total_seconds()/3600 if capture else None,
                             last_row=str(last) if last else None,
                             row_age_calendar_days=(morning.date()-last).days if last else None))
        if capture:assert capture.astimezone(morning.tzinfo).date()<morning.date() and capture<cutoff
        morning+=timedelta(days=1)
    with (OUT/'coverage_daily.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=coverage[0].keys());w.writeheader();w.writerows(coverage)
    summary=dict(bodies=len(records),total_bytes=sum(r['bytes'] for r in records),
                 metadata_integrity_passed=True,synthetic_asof_passed=True,revisions=revisions,records=records,
                 source_admission='OPEN: methodology and model support not admitted',
                 asof_contract='capture Moscow date strictly earlier than origin Moscow date',
                 daily_calendar_mornings=len(coverage),available_mornings=sum(r['capture_utc'] is not None for r in coverage),
                 max_row_age_calendar_days=max(r['row_age_calendar_days'] or 0 for r in coverage))
    assert summary['total_bytes']<=2000000
    (OUT/'validation_all.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('records','revisions')}))

if __name__=='__main__':main()
