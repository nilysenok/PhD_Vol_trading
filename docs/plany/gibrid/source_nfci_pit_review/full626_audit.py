"""Independent full collection audit; 2019 macro data are collection-only."""
from pathlib import Path
from datetime import date,datetime,timedelta
from decimal import Decimal
from collections import Counter
import csv,hashlib,json,statistics,sys,math
import numpy as np
from docs.plany.gibrid.source_nfci_pit_review.partial_metadata import inspect,state
from docs.plany.gibrid.source_nfci_pit_review.publication_check import clean,no_cookie
from docs.plany.gibrid.source_nfci_pit_review.check import clock

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'source_nfci_pit';OUT=Path(__file__).resolve().parent
P=SRC/'public_full626'


def same_record(a,b):
    assert a.keys()==b.keys()
    for key,value in b.items():
        if isinstance(value,int):assert float(a[key])==value,(key,a[key],value)
        elif isinstance(value,float):assert math.isclose(float(a[key]),value,rel_tol=1e-12,abs_tol=1e-14),(key,a[key],value)
        else:assert a[key]==value,(key,a[key],value)


def audit():
    clock();raw=(P/'manifest.json').read_bytes();rows=json.loads(raw);no_cookie(rows)
    expected={(s,str(date(2014,1,3)+timedelta(days=7*k))) for s in ('NFCI','ANFCI') for k in range(313)}
    actual={(r['series'],r['vintage_date']) for r in rows}
    assert len(rows)==len(actual)==626 and actual==expected
    link_bytes=(P/'LINKAGE.json').read_bytes();link=json.loads(link_bytes);no_cookie(link)
    assert link['records']==626 and link['source_model_admission'] is False
    assert hashlib.sha256(raw).hexdigest()==link['public_sha256']
    entries={};counts=Counter();revisions=[]
    for m in rows:
        parsed=inspect(m);entries[parsed['series'],parsed['friday']]=parsed
        assert m['rows']==len(parsed['observations'])
        assert m['missing_dates']==[d for d,x in parsed['observations'] if x is None]
        assert m['last_observation']==max(d for d,x in parsed['observations'])
        for day,x in parsed['observations']:
            counts['NA' if x is None else 'zero' if Decimal(x)==0 else 'negative' if Decimal(x)<0 else 'positive']+=1
    assert sum(r['bytes'] for r in rows)<=2000000
    for series in ('NFCI','ANFCI'):
        previous=None
        for k in range(313):
            v=str(date(2014,1,3)+timedelta(days=7*k))
            current={d:None if x is None else Decimal(x) for d,x in entries[series,v]['observations']}
            assert current
            if previous is not None:
                common=previous.keys()&current.keys()
                changed=[d for d in common if previous[d]!=current[d]]
                revisions.append(dict(series=series,from_vintage=previous_v,to_vintage=v,
                                      common=len(common),revised=len(changed),
                                      new_observations=len(current.keys()-previous.keys()),
                                      max_abs_revision=float(max((abs(current[d]-previous[d]) for d in changed),default=0))))
            previous=current;previous_v=v
    with (SRC/'weekly/adjacent_revisions.csv').open() as stream:
        saved=list(csv.DictReader(stream))
    assert len(saved)==len(revisions)
    for a,b in zip(saved,revisions):same_record(a,b)
    # Source origin clocks only: lazy NPZ s arrays, no model values or Y.
    coverage=[];groups={}
    for tag,year in [('full',2016),('T2019',2018)]:
        with np.load(BASE/'early_830'/f'prefix_{tag}.npz',allow_pickle=False) as a:axis=a['s']
        for origin in axis:
            day=date.fromisoformat(str(origin));block=str(year) if day.year==year else f'{day.year}Q{(day.month-1)//3+1}'
            for series in ('NFCI','ANFCI'):
                r=state(entries,day,series);assert r['status']=='KNOWN_FINITE'
                value=dict(branch=tag,origin=str(day),block=block,series=series,vintage_date=r['requiredFriday'],
                           observation_date=r['observationDate'],known=1,value=r['value'],
                           observation_age_days=r['observationAgeDays'],vintage_age_days=r['vintageAgeDays'])
                coverage.append(value);groups.setdefault((tag,block,series),[]).append(value)
    with (SRC/'weekly/origin_states.csv').open() as stream:
        published=list(csv.DictReader(stream))
    assert len(published)==len(coverage)
    for a,b in zip(published,coverage):same_record(a,b)
    summaries=[]
    for (tag,block,series),g in sorted(groups.items()):
        ages=[r['observation_age_days'] for r in g]
        summaries.append(dict(branch=tag,block=block,series=series,origins=len(g),known=len(g),
                              vintages=len({r['vintage_date'] for r in g}),min_age=min(ages),
                              median_age=statistics.median(ages),max_age=max(ages)))
    with (SRC/'weekly/origin_coverage.csv').open() as stream:
        published=list(csv.DictReader(stream))
    assert len(published)==len(summaries)
    for a,b in zip(published,summaries):same_record(a,b)
    # Match the independent release pilot on both series; filter is exact per Friday.
    pilot_manifest=json.loads((SRC/'public/manifest.json').read_text())+json.loads((SRC/'public/holiday_manifest.json').read_text())
    pm={(r['series'],r['vintage_date']):r for r in pilot_manifest};pilot_checks=0
    for series in ('NFCI','ANFCI'):
        for friday,vintage in [('2014-07-04','2014-07-02'),('2018-01-05','2018-01-04')]:
            record=pm[series,vintage];blob=(SRC/record['file']).read_bytes()
            assert hashlib.sha256(blob).hexdigest()==record['sha256']
            full=dict(list(csv.reader(blob.decode('utf-8-sig').splitlines()))[1:])
            r=entries[series,friday];lo=str(date.fromisoformat(friday)-timedelta(days=21))
            want={d:Decimal(x) for d,x in full.items() if lo<=d<=friday}
            assert {d:Decimal(x) for d,x in r['observations']}==want
            pilot_checks+=1
    assert pilot_checks==4
    from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive,SourceNotAdmitted
    typed=MetadataArchive(manifest_path=P/'manifest.json')
    for (series,vintage),r in entries.items():
        origin=date.fromisoformat(vintage)+timedelta(days=2)
        got=typed.metadata_state(origin,series);ref=state(entries,origin,series)
        assert got.known==ref['known'] and got.value==ref['value'] and got.body_sha==ref['sha256']
    try:typed.model_states()
    except SourceNotAdmitted:pass
    else:raise AssertionError('Full source collection opened model states')
    # Prove earlier public snapshots and their signed domains did not move.
    early=json.loads((OUT/'early520_admission.json').read_text())
    assert early['scope']=='DEV2016_2018_SOURCE_ONLY' and early['predictor_admission'] is False
    e=(SRC/'public_early520/manifest.json').read_bytes()
    assert hashlib.sha256(e).hexdigest()==early['public_manifest_sha256']
    assert hashlib.sha256((SRC/'public_early520/LINKAGE.json').read_bytes()).hexdigest()==early['linkage_sha256']
    selected=[r for r in rows if r['vintage_date']<='2018-12-21'];assert selected==json.loads(e)
    old=json.loads((OUT/'publication_validation.json').read_text())
    p=(SRC/'public/frozen153_manifest.json').read_bytes();assert hashlib.sha256(p).hexdigest()==old['public_sha256']
    old_rows=json.loads(p);keys={(r['series'],r['vintage_date']) for r in old_rows}
    assert [r for r in rows if (r['series'],r['vintage_date']) in keys]==old_rows
    retries=[]
    for row in rows:
        if row.get('attempt_number',1)==1:continue
        assert row['attempt_number']==2
        stem=f"{row['series']}_{row['vintage_date']}"
        fail_path=P/'failures'/f'{stem}_attempt1.json';ok_path=P/'failures'/f'{stem}_attempt2.json'
        fail=json.loads(fail_path.read_text());ok=json.loads(ok_path.read_text());no_cookie(fail);no_cookie(ok)
        assert row==ok and fail['status']==502 and fail['passed'] is False
        assert fail['url']==row['url'] and fail['final_url']==row['final_url']
        blob=(P/'failures'/f'{stem}_attempt1.html').read_bytes()
        assert len(blob)==fail['bytes'] and hashlib.sha256(blob).hexdigest()==fail['sha256']
        assert row['previous_failure_body_sha256']==fail['sha256']
        elapsed=(datetime.fromisoformat(row['retrieved_at_utc'])-datetime.fromisoformat(fail['retrieved_at_utc'])).total_seconds()
        assert elapsed>=60
        retries.append(dict(series=row['series'],vintage_date=row['vintage_date'],same_url=True,
                            preserved_failure_sha256=fail['sha256'],elapsed_seconds=elapsed,attempt_number=2))
    assert len(retries)==link['successful_retries']==2
    for f in (P/'failures').glob('*.json'):no_cookie(json.loads(f.read_text()))
    result=dict(passed=True,scope='FULL2014_2019_COLLECTION_ONLY',responses=626,
                bytes=sum(r['bytes'] for r in rows),values=dict(counts),
                revisions_compared=len(revisions),revision_pairs_changed=sum(r['revised']>0 for r in revisions),
                origin_states_compared=len(coverage),coverage_rows_compared=len(summaries),retries=retries,
                public_manifest_sha256=link['public_sha256'],original_manifest_sha256=link['original_sha256'],
                linkage_sha256=hashlib.sha256(link_bytes).hexdigest(),
                early520_unchanged=True,public153_unchanged=True,
                source_model_scope_unchanged='DEV2016_2018_SOURCE_ONLY',
                source_model_admission_2019=False,predictor_admission=False,Russian_model_values_read=False)
    return rows,link,result


def main():
    rows,link,result=audit();target=OUT/'full626_collection_validation.json'
    if '--check' in sys.argv:
        assert json.loads(target.read_text())==result
        print('PASS: full626 collection only; earlier source/model scope unchanged')
    else:
        raw=(SRC/'frozen626_manifest.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==link['original_sha256'] and clean(json.loads(raw))==rows
        for f in (P/'failures').glob('*.json'):
            assert clean(json.loads((SRC/'weekly/failures'/f.name).read_text()))==json.loads(f.read_text())
        assert not target.exists(),'Use --check for an existing signed audit'
        target.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='retries'}))

if __name__=='__main__':main()
