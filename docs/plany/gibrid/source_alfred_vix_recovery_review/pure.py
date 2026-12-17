"""Independent artificial recovery durability/budget/reason checks; no HTTP."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError
import json
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.storage import Ledger
from ..source_alfred_vix_dense.driver import run as collect
from ..source_alfred_vix_dense.fixtures import rows,response,FakeTransport
from ..source_alfred_vix_recovery.ledger import RecoveryLedger
from ..source_alfred_vix_recovery import seed as S
from ..source_alfred_vix_recovery.reason import trace
from ..source_alfred_vix_recovery.snapshot import sha


def denied(fn):
    try:fn()
    except C.GateError:return
    raise AssertionError('unsafe recovery action accepted')


def run():
    with TemporaryDirectory() as tmp:
        t=Path(tmp);r=rows(3);old=Ledger(t/'old')
        for row in r[:3]:
            old.begin(row);x=response(row)
            if row==r[2]:x.update(status=502,body=b'FAILED_NONZERO',error='HTTPError')
            old.finish(row,x)
        failed=C.key(r[2]);seedkeys=[C.key(x) for x in r[:2]]
        original=sha(old.path('results',r[2]));oldbytes=old.total_bytes()
        plan=dict(seed_accepted_keys=seedkeys,old_seal_sha256='synthetic',controlled_retry_key=failed,
            original_failure_result_sha256=original,inherited_rejected_bytes=len(b'FAILED_NONZERO'),
            schedule=[dict(key=C.key(x),row=x) for x in r[2:]])
        with patch.object(S.C,'load_plan',return_value=r):S.seed(t/'new',plan,old=old.root,seal_sha='synthetic')
        seal=dict(files={'work/'+str(p.relative_to(old.root)):dict(sha256=sha(p)) for p in old.root.rglob('*') if p.is_file()})
        new=RecoveryLedger(t/'new',plan,seal=seal)
        assert new.total_bytes()==oldbytes
        denied(lambda:new.begin(r[0]))
        fake=FakeTransport();result=collect(r,new,fake)
        assert len(fake.calls)==4 and result['network_jobs']==4
        assert old.total_bytes()==oldbytes and sha(old.path('results',r[2]))==original
        record=new.existing(r[2]);assert record['attempt_number']==2 and record['previous_failure_result_sha256']==original
        outcome=new.root/'resolution/attempt2_outcome.json';saved=outcome.read_bytes();outcome.unlink()
        denied(lambda:new.existing(r[2]));outcome.write_bytes(saved)
        p=new.path('results',r[3]);raw=p.read_bytes();item=json.loads(raw);item['attempt_number']=2;p.write_text(json.dumps(item))
        denied(lambda:new.existing(r[3]));p.write_bytes(raw)
        again=FakeTransport();collect(r,new,again);assert not again.calls
        # Any new orphan stops without a repeat, even if a transport would otherwise accept.
        orphan=RecoveryLedger(t/'orphan',{**plan,'seed_accepted_keys':[]},seal=seal)
        orphan.begin(r[3]);denied(lambda:orphan.existing(r[3]))
        # Inherited rejected bytes are counted even when actual old failure happened to be empty.
        b=RecoveryLedger(t/'budget',{**plan,'seed_accepted_keys':[],'inherited_rejected_bytes':100},seal=seal)
        (b.root/'bodies').mkdir(parents=True);(b.root/'bodies/x.csv').write_bytes(b'123')
        assert b.total_bytes()==103
        class Full(RecoveryLedger):
            def total_bytes(self):return C.MAX_TOTAL-C.RESERVE+1
        full=Full(t/'full',{**plan,'seed_accepted_keys':[],'schedule':[dict(key=C.key(x)) for x in r]},seal=seal)
        none=FakeTransport();denied(lambda:collect(r,full,none));assert not none.calls
    sample='Cookie: first=SYNTHETIC_A; second=SYNTHETIC_B\nnextline'
    result=trace(URLError(ValueError(sample)))
    assert 'SYNTHETIC_A' not in result['reason_detail'] and 'SYNTHETIC_B' not in result['reason_detail']
    assert all(ord(c)>=32 for c in result['reason_detail']) and len(result['reason_detail'])<=300
    u=trace(URLError(OSError(5,'test')));assert u['reason_errno']==5 and u['reason_type']=='builtins.OSError'
    return dict(passed=True,seed_never_rerequested=True,oldreject_immutable=True,retry_outcome_required=True,
        no_auto_repeat=True,nonzero_inherited_budget=True,pre_request_budget=True,sanitized_reason=True)
