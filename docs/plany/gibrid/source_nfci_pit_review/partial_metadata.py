"""Independent reference for partial metadata; never admits model use."""
from pathlib import Path
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal
from urllib.parse import urlparse,parse_qs
import csv,hashlib,io,json,sys,tempfile
import numpy as np

SRC=Path(__file__).resolve().parents[1]/'source_nfci_pit'
OUT=Path(__file__).resolve().parent
SERIES=('NFCI','ANFCI')
FIRST=date(2014,1,3)
LAST=date(2019,12,27)


def required(origin):
    day=origin-timedelta(days=2)
    return day-timedelta(days=(day.weekday()-4)%7)


def inspect(m):
    assert m['series'] in SERIES and m['passed'] and m['status']==200 and m['error'] is None
    vintage=date.fromisoformat(m['vintage_date']);assert vintage.weekday()==4
    assert FIRST<=vintage<=LAST
    start=vintage-timedelta(days=21)
    assert m['cosd']==str(start) and m['coed']==str(vintage)
    for key in ('url','final_url'):
        u=urlparse(m[key]);q=parse_qs(u.query)
        assert u.hostname=='alfred.stlouisfed.org' and u.path=='/graph/alfredgraph.csv'
        assert q==dict(id=[m['series']],vintage_date=[str(vintage)],cosd=[str(start)],coed=[str(vintage)])
    b=(SRC/'weekly/bodies'/m['file']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==m['sha256'] and len(b)==m['bytes']<=10000
    rows=list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))
    assert rows[0]==['observation_date',m['series']+'_'+vintage.strftime('%Y%m%d')]
    parsed=[]
    for day,value in rows[1:]:
        obs=date.fromisoformat(day);assert start<=obs<=vintage and obs.weekday()==4
        x=None if value in ('','.') else Decimal(value)
        assert x is None or x.is_finite()
        parsed.append([str(obs),None if x is None else str(x)])
    assert len(parsed)<=4 and [d for d,v in parsed]==sorted({d for d,v in parsed})
    upper=datetime.combine(vintage+timedelta(days=1),datetime.min.time(),tzinfo=timezone.utc)+timedelta(hours=12)
    assert m['clock_upper_bound_utc']==upper.isoformat()
    assert m['earliest_moscow_origin']==str(vintage+timedelta(days=2))
    return dict(series=m['series'],friday=str(vintage),sha256=m['sha256'],observations=parsed)


def state(entries,origin,series):
    assert series in SERIES
    want=required(origin);key=(series,str(want))
    out=dict(series=series,origin=str(origin),requiredFriday=str(want),
             earliestOrigin=str(want+timedelta(days=2)),source_model_admission=False)
    if want<FIRST or want>LAST:return dict(**out,status='OUTSIDE_REGISTERED_COLLECTION',known=None)
    if key not in entries:return dict(**out,status='NO_COLLECTION',known=None)
    item=entries[key];rows=item['observations']
    if not rows:return dict(**out,status='PROVIDER_EMPTY',known=False,sha256=item['sha256'])
    obs,value=rows[-1]
    if value is None:return dict(**out,status='PROVIDER_NA',known=False,observationDate=obs,sha256=item['sha256'])
    return dict(**out,status='KNOWN_FINITE',known=True,value=float(Decimal(value)),observationDate=obs,
                observationAgeDays=(origin-date.fromisoformat(obs)).days,
                vintageAgeDays=(origin-want).days,sha256=item['sha256'])


def synthetic():
    for val in ('-1.0','0','1.2',None):
        entries={('NFCI','2014-01-03'):dict(observations=[('2013-12-27',val)],sha256='sentinel')}
        r=state(entries,date(2014,1,5),'NFCI')
        assert r['known']==(val is not None)
        assert r['status']==('PROVIDER_NA' if val is None else 'KNOWN_FINITE')
    assert state({},date(2018,1,5),'NFCI')['status']=='NO_COLLECTION'
    # A previous downloaded vintage never fills a missing required week.
    old={('NFCI','2014-01-03'):dict(observations=[('2013-12-27','-1')],sha256='sentinel')}
    assert state(old,date(2014,1,12),'NFCI')['status']=='NO_COLLECTION'
    assert required(date(2014,1,4))==date(2013,12,27)
    assert required(date(2014,1,5))==date(2014,1,3)


def check_frozen():
    frozen=json.loads((OUT/'partial_snapshot.json').read_text())
    manifest=json.loads((SRC/'weekly/manifest.json').read_text())
    current={(m['series'],m['vintage_date']):m for m in manifest}
    for r in frozen['records']:
        assert inspect(current[r['series'],r['friday']])==r
    entries={(r['series'],r['friday']):r for r in frozen['records']}
    for old in frozen['native_37_origins_h1_h5_h22']+frozen['initial_2014_states']:
        want=state(entries,date.fromisoformat(old['origin']),old['series'])
        assert all(want[k]==v for k,v in old.items() if k!='h')
    assert state(entries,date(2018,1,5),'NFCI')==frozen['missing_2018_example']
    print('PASS: frozen partial metadata snapshot; later collection growth permitted')


def production():
    from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive,IncompleteCollection,SourceNotAdmitted
    frozen=json.loads((OUT/'partial_snapshot.json').read_text())
    archive=MetadataArchive()
    count=0
    for old in frozen['native_37_origins_h1_h5_h22']+frozen['initial_2014_states']:
        got=archive.metadata_state(date.fromisoformat(old['origin']),old['series'])
        assert got.required_friday.isoformat()==old['requiredFriday']
        assert got.earliest_origin.isoformat()==old['earliestOrigin']
        assert got.known==old['known'] and got.value==old.get('value')
        assert got.observation_date.isoformat()==old['observationDate']
        assert got.observation_age_days==old['observationAgeDays']
        assert got.vintage_age_days==old['vintageAgeDays'] and got.body_sha==old['sha256']
        count+=1
    with tempfile.TemporaryDirectory() as name:
        folder=Path(name);(folder/'bodies').mkdir()
        for text,expected in [('-1.5',-1.5),('0',0.),('.',None)]:
            b=f'observation_date,NFCI_20140103\n2013-12-27,{text}\n'.encode()
            row=dict(series='NFCI',vintage_date='2014-01-03',file='synthetic.csv',
                     passed=True,sha256=hashlib.sha256(b).hexdigest(),cosd='2013-12-13',coed='2014-01-03')
            (folder/'bodies'/'synthetic.csv').write_bytes(b)
            (folder/'manifest.json').write_text(json.dumps([row]))
            a=MetadataArchive(folder)
            r=a.metadata_state(date(2014,1,5),'NFCI')
            assert r.value==expected and r.known==(expected is not None)
            try:a.metadata_state(date(2014,1,12),'NFCI')
            except IncompleteCollection:pass
            else:raise AssertionError('missing week was silently carried forward')
            try:a.model_states()
            except SourceNotAdmitted:pass
            else:raise AssertionError('metadata opened model admission')
    print(f'PASS: production typed API {count} states; negative/zero/NA/missing/model guard')


def main():
    synthetic()
    if '--check' in sys.argv:
        check_frozen();production();return
    assert not (OUT/'partial_snapshot.json').exists(),'Frozen snapshot exists; use --check'
    # Atomic live manifest is sampled once, producing a reproducible snapshot.
    b=(SRC/'weekly/manifest.json').read_bytes();manifest=json.loads(b)
    records=[inspect(m) for m in manifest];entries={(r['series'],r['friday']):r for r in records}
    assert len(entries)==len(records)
    end=None;d=FIRST
    while d<=LAST and all((s,str(d)) in entries for s in SERIES):end=d;d+=timedelta(days=7)
    prefix_end=d-timedelta(days=1) if end else None
    # The complete metadata prefix is measured by expected Friday, not latest body.
    checks=[]
    for h in (1,5,22):
        with np.load(SRC.parent/'early_835'/f'full_2015Q2_{h}.npz',allow_pickle=False) as a:
            origins=np.unique(a['train_s'])
        assert len(origins)==37
        for origin in origins:
            day=date.fromisoformat(str(origin))
            for series in SERIES:
                r=state(entries,day,series)
                assert r['status']=='KNOWN_FINITE',(h,r)
                assert prefix_end is not None and required(day)<=end
                checks.append(dict(h=h,**r))
    initial=[]
    from models_v2.gl3v.gibrid.screen591 import source
    axis=np.unique(source('2016-12-31').date.to_numpy('datetime64[D]'))
    for origin in axis[(axis>=np.datetime64('2014-07-11'))&(axis<np.datetime64('2015-01-01'))]:
        for series in SERIES:
            r=state(entries,date.fromisoformat(str(origin)),series)
            assert r['status']=='KNOWN_FINITE'
            initial.append(r)
    missing=state(entries,date(2018,1,5),'NFCI')
    assert missing['status']=='NO_COLLECTION',missing
    result=dict(scope='PARTIAL_METADATA_ONLY_NO_MODEL',checked_responses=len(records),
                manifest_sha256=hashlib.sha256(b).hexdigest(),records=records,
                contiguous_fridays_through=str(end),first_unverified_friday=str(d),
                native_37_origins_h1_h5_h22=checks,initial_2014_states=initial,
                missing_2018_example=missing,source_model_admission=False,
                synthetic_typed_states_passed=True)
    (OUT/'partial_snapshot.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','native_37_origins_h1_h5_h22','initial_2014_states')}))

if __name__=='__main__':main()
