"""Independent pilot/revision/window/conditional clock audit, strictly offline."""
from pathlib import Path
from datetime import datetime,date,time,timedelta,timezone
from decimal import Decimal
from zoneinfo import ZoneInfo
from urllib.parse import urlparse,parse_qs
import csv,hashlib,io,json

SRC=Path(__file__).resolve().parents[1]/'source_nfci_pit'
OUT=Path(__file__).resolve().parent


def body(m):
    blob=(SRC/m['file']).read_bytes()
    assert len(blob)==m['bytes'] and hashlib.sha256(blob).hexdigest()==m['sha256']
    assert m['status']==200
    for name in ('url','final_url'):
        u=urlparse(m[name]);q=parse_qs(u.query)
        assert u.scheme=='https' and u.hostname=='alfred.stlouisfed.org' and u.path=='/graph/alfredgraph.csv'
        assert q['id']==[m['series']] and q['vintage_date']==[m['vintage_date']]
    parsed=list(csv.reader(io.StringIO(blob.decode('utf-8-sig'))))
    assert parsed[0]==['observation_date',m['series']+'_'+m['vintage_date'].replace('-','')]
    data={}
    for r in parsed[1:]:
        assert len(r)==2
        day=date.fromisoformat(r[0]);assert str(day)<=m['vintage_date'] and day not in data
        number=None if r[1].strip() in ('','.') else Decimal(r[1])
        assert number is None or number.is_finite()
        data[day]=number
    assert data and list(data)==sorted(data)
    return data


def clock():
    d=date(2014,1,1);stop=date(2020,1,1);fridays=[];mos=ZoneInfo('Europe/Moscow')
    while d<stop:
        if d.weekday()==4:fridays.append(d)
        # Conditional on the official vintage D civil-day interpretation.
        upper=datetime.combine(d+timedelta(days=1),time(12),tzinfo=timezone.utc)
        origin=datetime.combine(d+timedelta(days=2),time(0),tzinfo=mos)
        assert origin.astimezone(timezone.utc)>upper
        assert upper.astimezone(mos).date()<origin.date()
        # Exhaustive integer civil offsets; intermediate offsets have same extrema.
        for offset in range(-12,15):
            end=datetime.combine(d+timedelta(days=1),time(0),tzinfo=timezone(timedelta(hours=offset)))
            assert end.astimezone(timezone.utc)<=upper
        d+=timedelta(days=1)
    assert len(fridays)==313
    return dict(fridays=len(fridays),requests_for_two_series=2*len(fridays),
                upper_bound='end vintage D in any civil offset UTC-12..UTC+14 <= D+1 12:00 UTC',
                first_permitted_Moscow_origin='D+2 calendar date',
                conditional_on_official_day_semantics=True,ingestion_delay_assumption=False)


def main():
    metas=json.loads((SRC/'manifest.json').read_text())+json.loads((SRC/'holiday_manifest.json').read_text())
    assert len(metas)==10
    data={(m['series'],m['vintage_date']):body(m) for m in metas}
    revisions=[]
    for series,expected in [('NFCI',146),('ANFCI',365)]:
        a,b,c=[data[series,v] for v in ['2014-07-01','2014-07-02','2014-07-03']]
        assert max(a)==date(2014,6,20) and max(b)==date(2014,6,27) and b==c
        new=b.keys()-a.keys();changed={d for d in a.keys()&b.keys() if a[d]!=b[d]}
        assert len(new)+len(changed)==expected
        assert new=={date(2014,6,27)}
        assert b[max(b)]==Decimal('-.97' if series=='NFCI' else '-.49')
        jan3,jan4=[data[series,v] for v in ['2018-01-03','2018-01-04']]
        assert max(jan3)==date(2017,12,22) and max(jan4)==date(2017,12,29)
        revisions.append(dict(series=series,new=len(new),revised=len(changed),holiday_latest_changed=True))
    probes=json.loads((SRC/'friday_probe.json').read_text());assert len(probes)==2
    for m,ref in zip(probes,['2014-07-02','2018-01-04']):
        short=body(m);full=data['NFCI',ref]
        d=date.fromisoformat(m['vintage_date']);assert d.weekday()==4
        lo=d-timedelta(days=21);assert str(lo)==m['cosd'] and str(d)==m['coed']
        for name in ('url','final_url'):
            q=parse_qs(urlparse(m[name]).query)
            assert q['cosd']==[str(lo)] and q['coed']==[str(d)]
        expected={t:v for t,v in full.items() if lo<=t<=d}
        assert short==expected and len(short)==3
    result=dict(pilot_responses=10,friday_probes=2,
                unique_bytes=sum(m['bytes'] for m in metas+probes),revisions=revisions,
                clock=clock(),integrity_passed=True,
                metadata_collection_phase='PASS_BOUNDED_FRIDAY_COLLECTION_ONLY',
                source_model_admission=False)
    (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
