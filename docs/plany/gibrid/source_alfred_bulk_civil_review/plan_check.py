"""Independent date-only carrier/key geometry; no source observations."""
from datetime import date,timedelta
from hashlib import sha256
import csv
from ..source_alfred_bulk_civil import spec


def run():
    def rows(path):
        with path.open() as stream:return list(csv.DictReader(stream))
    origins=rows(spec.PLAN/'ORIGINS.csv');keys=rows(spec.PLAN/'KEYS.csv')
    assert len(origins)==1667 and len(keys)==3334
    days=[date(2014,6,9)+timedelta(days=k) for k in range(1667)]
    assert origins==[dict(origin=str(d),vintage=str(d-timedelta(days=2))) for d in days]
    batches={r['batch_id']:r for r in rows(spec.PLAN/'BATCHES.csv')}
    seen=set()
    for r in keys:
        k=(r['series'],r['vintage']);assert k not in seen;seen.add(k)
        b=batches[r['batch_id']];ds=b['vintages'].split();i=int(r['expected_column'])-1
        assert b['series']==r['series'] and ds[i]==r['vintage']
        d=date.fromisoformat(r['vintage'])
        assert r['origin']==str(d+timedelta(days=2)) and r['logical_obs_start']==str(d-timedelta(days=21))
        assert r['logical_obs_end']==r['vintage']
        assert (r['carrier_obs_start'],r['carrier_obs_end'])==(b['obs_start'],b['obs_end'])
    assert seen=={(s,str(d-timedelta(days=2))) for s in spec.SERIES for d in days}
    old=spec.ROOT.parent/'source_alfred_vix_method/DENSE_REQUESTS.csv'
    assert sha256(old.read_bytes()).hexdigest()=='cdb7acfae59e6c98c4fb75e80b1fd870051bc3f0e22e522f03da319a75711403'
    native=rows(old);oldkeys={(r['series'],r['vintage']) for r in native}
    assert len(oldkeys)==2304 and oldkeys<=seen
    return dict(passed=True,all_civil_origins=1667,exact_keys=3334,old_keys_preserved=2304,
        observation_or_model_values_read=False)
