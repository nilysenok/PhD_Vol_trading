"""Superseding all-civil date grid only. No source quotes/teachers/model rows/HTTP."""
from datetime import date,timedelta
from hashlib import sha256
import csv,io,json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'source_alfred_vix_method'
OLD_SHA='cdb7acfae59e6c98c4fb75e80b1fd870051bc3f0e22e522f03da319a75711403'


def encoded(rows):
    out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return out.getvalue().encode()


def run(check=False):
    old=(OLD/'DENSE_REQUESTS.csv').read_bytes();assert sha256(old).hexdigest()==OLD_SHA
    native=list(csv.DictReader(io.StringIO(old.decode())))
    oldkeys={(r['series'],r['vintage']) for r in native};oldorigins={r['origin'] for r in native}
    assert len(oldkeys)==2304 and len(oldorigins)==1152
    first,last=date(2014,6,9),date(2018,12,31)
    origins=[first+timedelta(days=i) for i in range((last-first).days+1)]
    assert len(origins)==1667 and oldorigins<={str(s) for s in origins}
    ds=[str(s-timedelta(days=2)) for s in origins]
    keys,batches=[],[]
    for series in ('VIXCLS','VXVCLS'):
        for start in range(0,len(ds),128):
            selected=ds[start:start+128];batch=f'{series}_C{start//128+1:02d}'
            begin=str(date.fromisoformat(selected[0])-timedelta(days=21));end=selected[-1]
            batches.append(dict(batch_id=batch,series=series,batch=start//128+1,vintage_count=len(selected),
                vintage_first=selected[0],vintage_last=end,obs_start=begin,obs_end=end,vintages=' '.join(selected)))
            for i,d in enumerate(selected,1):
                keys.append(dict(series=series,vintage=d,origin=str(date.fromisoformat(d)+timedelta(days=2)),
                    batch_id=batch,expected_column=i,logical_obs_start=str(date.fromisoformat(d)-timedelta(days=21)),
                    logical_obs_end=d,carrier_obs_start=begin,carrier_obs_end=end))
    newkeys={(r['series'],r['vintage']) for r in keys}
    assert len(newkeys)==len(keys)==3334 and oldkeys<=newkeys and len(batches)==28
    assert [r['vintage_count'] for r in batches]==([128]*13+[3])*2
    oldmap={(r['series'],r['vintage']):r for r in native}
    newmap={(r['series'],r['vintage']):r for r in keys}
    for k in oldkeys:
        a,b=oldmap[k],newmap[k]
        assert (a['origin'],a['cosd'],a['coed'])==(b['origin'],b['logical_obs_start'],b['logical_obs_end'])
    payload={'ORIGINS.csv':encoded([dict(origin=str(s),vintage=str(s-timedelta(days=2))) for s in origins]),
             'BATCHES.csv':encoded(batches),'KEYS.csv':encoded(keys)}
    manifest=dict(scope='SUPERSEDING_ALLCIVIL_SOURCE_ONLY_NOT_NEW_MODEL_TEACHERS_OR_SCORES',
        origins=1667,keys=3334,batches=28,series_count=2,chunk128=26,final_chunks3=2,
        old_origins=1152,old_keys=2304,old_keys_exact_subset=True,additional_origins=515,additional_keys=1030,
        first_origin=str(first),last_origin=str(last),first_vintage=ds[0],last_vintage=ds[-1],
        original_native_request_sha256=OLD_SHA,http_requests=0,numeric_values_read=False,
        GETforms=2,POSTs=28,max_artifact_GETs=28,max_HTTP_requests=58,
        max_observed_body_bytes=15794810,max_accepted_uncompressed_bytes=140000000,
        source_model_admission=False,predictor_admission=False,
        artifacts={n:sha256(v).hexdigest() for n,v in payload.items()})
    payload['manifest.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    for name,value in payload.items():
        path=ROOT/name
        if check:assert path.read_bytes()==value,path
        else:
            with path.open('xb') as stream:stream.write(value)
    print('PASS: allcivil1667/3334/28, native1152/2304 exact subset, dates only; HTTP0/numeric0')


if __name__=='__main__':run('--check' in sys.argv)
