"""Independent exact early520 source-input admission, never predictor admission."""
from pathlib import Path
from datetime import date,timedelta
from decimal import Decimal
from collections import Counter
import csv,hashlib,json,sys
import numpy as np
from docs.plany.gibrid.source_nfci_pit_review.partial_metadata import inspect,state,synthetic
from docs.plany.gibrid.source_nfci_pit_review.publication_check import clean,no_cookie
from docs.plany.gibrid.source_nfci_pit_review.check import clock

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'source_nfci_pit'
OUT=Path(__file__).resolve().parent
P=SRC/'public_early520'


def audit():
    synthetic();clock()
    b=(P/'manifest.json').read_bytes();rows=json.loads(b);no_cookie(rows)
    expected={(s,str(date(2014,1,3)+timedelta(days=7*k))) for k in range(260) for s in ('NFCI','ANFCI')}
    actual={(r['series'],r['vintage_date']) for r in rows}
    assert len(rows)==len(actual)==520 and actual==expected
    link_bytes=(P/'LINKAGE.json').read_bytes();link=json.loads(link_bytes);no_cookie(link)
    assert link['records']==520 and link['first_friday']=='2014-01-03'
    assert link['last_friday']=='2018-12-21' and link['max_origin_date']=='2018-12-29'
    assert hashlib.sha256(b).hexdigest()==link['public_sha256']
    records=[inspect(m) for m in rows]
    entries={(r['series'],r['friday']):r for r in records}
    revisions=[];counts=Counter();latest_na=0
    for series in ('NFCI','ANFCI'):
        previous=None
        for k in range(260):
            friday=str(date(2014,1,3)+timedelta(days=7*k));r=entries[series,friday]
            current={d:None if v is None else Decimal(v) for d,v in r['observations']}
            assert current,'Empty provider CSV needs separate investigation before admission'
            for v in current.values():
                counts['NA' if v is None else 'negative' if v<0 else 'zero' if v==0 else 'positive']+=1
            latest=max(current);latest_na+=current[latest] is None
            if previous is not None:
                common=previous.keys()&current.keys()
                changed=[d for d in common if previous[d]!=current[d]]
                revisions.append(dict(series=series,friday=friday,common=len(common),changed=len(changed),
                                      missing_transitions=sum((previous[d] is None)!=(current[d] is None) for d in common)))
            previous=current
    # Confirm the existing public typed API against the independent source reference.
    from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive,IncompleteCollection,SourceNotAdmitted
    archive=MetadataArchive(manifest_path=P/'manifest.json');checks=0
    for series,friday in sorted(entries):
        origin=date.fromisoformat(friday)+timedelta(days=2)
        got=archive.metadata_state(origin,series);ref=state(entries,origin,series)
        assert got.known==ref['known']
        assert got.required_friday.isoformat()==ref['requiredFriday']
        assert got.body_sha==ref['sha256']
        assert got.observation_date.isoformat()==ref['observationDate']
        if got.known:assert got.value==ref['value']
        checks+=1
    coverage=[]
    # Read date-only arrays already verified against the S01 axes. No RV or Y is materialized.
    axes=[]
    for tag in ('full','T2019'):
        with np.load(BASE/'early_830'/f'prefix_{tag}.npz',allow_pickle=False) as source_dates:
            axes.append(source_dates['s'])
    with (BASE/'warm_836/daily.csv').open() as f:
        axes.append(np.array([r['origin'] for r in csv.DictReader(f)],dtype='datetime64[D]'))
    axis=np.unique(np.concatenate(axes))
    axis=axis[(axis>=np.datetime64('2014-06-09'))&(axis<=np.datetime64('2018-12-29'))]
    for value in axis:
        origin=date.fromisoformat(str(value))
        for series in ('NFCI','ANFCI'):
            ref=state(entries,origin,series);assert ref['status']!='NO_COLLECTION'
            got=archive.metadata_state(origin,series)
            assert got.known==ref['known'] and got.body_sha==ref['sha256']
            if got.known:assert got.value==ref['value']
            coverage.append(ref)
    try:archive.metadata_state(date(2019,1,1),'NFCI')
    except IncompleteCollection:pass
    else:raise AssertionError('2019 source rows leaked into early520')
    try:archive.model_states()
    except SourceNotAdmitted:pass
    else:raise AssertionError('unguarded predictor access opened')
    details=dict(value_counts=dict(counts),latest_provider_na=latest_na,
                 revision_pairs=len(revisions),revision_pairs_changed=sum(r['changed']>0 for r in revisions),
                 metadata_states_checked=checks,real_origin_states=len(coverage),revisions=revisions)
    return rows,link,coverage,details


def payload(link):
    return dict(passed=True,source_model_admission=True,predictor_admission=False,
                scope='DEV2016_2018_SOURCE_ONLY',responses=520,
                first_friday='2014-01-03',last_friday='2018-12-21',max_origin_date='2018-12-29',
                public_manifest_sha256=link['public_sha256'],original_manifest_sha256=link['original_sha256'],
                linkage_sha256=hashlib.sha256((P/'LINKAGE.json').read_bytes()).hexdigest(),
                public_manifest='source_nfci_pit/public_early520/manifest.json',
                allowed_fields=['latest_vintage_NFCI','latest_vintage_ANFCI','observation_age_days','vintage_age_days'],
                units='standardized signed index levels, not percent volatility or RV',
                clock='official ALFRED civil-day semantics; upper bound D+1 12UTC; Moscow origin >= D+2',
                known_rule='finite numeric values including negative and zero; true provider NA stays unknown',
                no_collection_rule='IncompleteCollection; never provider NA or forecast fallback',
                revisions='use selected Friday vintage only; no later-vintage backfill',
                permitted_use='registered dev support/training only after model-card and independent gates; no quality claim')


def main():
    rows,link,coverage,details=audit()
    result=payload(link);target=OUT/'early520_admission.json'
    if '--check' in sys.argv:
        assert json.loads(target.read_text())==result
        assert json.loads((OUT/'early520_details.json').read_text())==details
        print('PASS: public early520 source admission, hashes/CSV/clock/revisions/typed states; predictor gate closed')
        return
    # Signing requires local original metadata equivalence; public --check does not.
    raw=(SRC/'frozen520_manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==link['original_sha256']
    assert clean(json.loads(raw))==rows
    assert not target.exists(),'Admission exists; use --check'
    (OUT/'early520_details.json').write_text(json.dumps(details,indent=2)+'\n')
    (OUT/'early520_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('allowed_fields','clock','permitted_use')}))

if __name__=='__main__':main()
