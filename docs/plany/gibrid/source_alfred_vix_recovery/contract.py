"""V2 bindings, with all accepted numeric/date/header gates unchanged in V1."""
from pathlib import Path
import hashlib,json
from ..source_alfred_vix_dense import contract as C
from .snapshot import load_plan,HERE,sha
SCOPE='DENSE_VIX_ASOF_2014_2018_CONTROLLED_RECOVERY_V2'
FILES=('contract.py','snapshot.py','ledger.py','seed.py','reason.py','transport.py',
       'admission.py','cli.py','metadata.py','synthetic.py','fixtures.py')

def code_seal():return {n:sha(HERE/n) for n in FILES}
def code_digest():return hashlib.sha256(json.dumps(code_seal(),sort_keys=True).encode()).hexdigest()
def plan_sha():return sha(HERE/'RECOVERY_PLAN.json')
def permitted():
    p=load_plan();schedule=p['schedule']
    C.require(len(schedule)==1933 and len({x['key'] for x in schedule})==1933,'new schedule')
    C.require(sum(x['kind']=='CONTROLLED_RETRY_ONCE' for x in schedule)==1,'retry count')
    original={C.key(r):r for r in C.load_plan()}
    for x in schedule:C.require(original[x['key']]==x['row'],'recovery query changed')
    return {x['key']:x for x in schedule}
