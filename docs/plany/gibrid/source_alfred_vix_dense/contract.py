"""Frozen date-only source contract. Import is inert."""
from pathlib import Path
from datetime import date,timedelta
import csv,hashlib,json,urllib.parse
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
METHOD=BASE/'source_alfred_vix_method'
PLAN_SHA='cdb7acfae59e6c98c4fb75e80b1fd870051bc3f0e22e522f03da319a75711403'
ORIGINS_SHA='a0c6e1e68237f292b9ce9ccf52d087d040de78ff2e5bc93eeb54d35ea9f3fc8a'
SERIES=('VIXCLS','VXVCLS')
MAX_BODY=8000
MAX_TOTAL=2000000
RESERVE=2*(MAX_BODY+1)
SCOPE='DENSE_VIX_ASOF_2014_2018_SOURCE_ONLY'

class GateError(RuntimeError):pass
class IncompleteCollection(GateError):pass
class NetworkNotAdmitted(GateError):pass

def require(condition,message):
    if not condition:raise GateError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(row):return row['series']+'_'+row['vintage']

def url(row):
    params=dict(id=row['series'],vintage_date=row['vintage'],cosd=row['cosd'],coed=row['coed'])
    return 'https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+urllib.parse.urlencode(params)

def load_plan():
    p=METHOD/'DENSE_REQUESTS.csv';orig=METHOD/'DENSE_ORIGINS.csv'
    require(sha(p)==PLAN_SHA and sha(orig)==ORIGINS_SHA,'frozen plan hash mismatch')
    with p.open() as f:rows=list(csv.DictReader(f))
    require(len(rows)==2304 and len({key(r) for r in rows})==2304,'request set duplicate/count')
    require(sum(r['action']=='REUSE_VERIFIED_EXACT' for r in rows)==2,'reuse count')
    for r in rows:
        d=date.fromisoformat(r['vintage']);s=date.fromisoformat(r['origin'])
        require(r['series'] in SERIES and s==d+timedelta(days=2),'series/origin clock')
        require(r['cosd']==str(d-timedelta(days=21)) and r['coed']==str(d),'window')
        require('2014-06-07'<=str(d)<='2018-12-27','date outside scope')
        require(r['action'] in ('PROPOSED_NEW_REQUEST','REUSE_VERIFIED_EXACT'),'action')
    return rows

def code_seal():
    names=('contract.py','gates.py','storage.py','driver.py','transport.py','admission.py','metadata.py','cli.py','reuse.py','synthetic.py','fixtures.py','synthetic_gates.py','synthetic_flow.py','synthetic_admission.py','synthetic_transport.py')
    return {n:sha(HERE/n) for n in names}

def code_digest():
    return hashlib.sha256(json.dumps(code_seal(),sort_keys=True).encode()).hexdigest()
