"""V2 acceptance, all sockets blocked; original real ledger is only read/hashed."""
from tempfile import TemporaryDirectory
import json,socket
from . import fixtures as F,contract as R
from .snapshot import load_plan,sha,HERE
from .seed import seed
from .ledger import RecoveryLedger

def main():
    calls=[];original=socket.socket.connect
    def no_network(self,address):calls.append(str(address));raise AssertionError('No network during V2 preparation')
    socket.socket.connect=no_network
    before=sha(HERE/'OLD_SEAL.json')
    try:
        plan=load_plan()
        results=dict(old_additions_stop=F.old_addition(),budget_resolution=F.seed_budget_resolution(),
            reason_close=F.reason_and_close(),admission_mutations=F.admission_bindings())
        with TemporaryDirectory() as tmp:
            links=seed(tmp,plan);ledger=RecoveryLedger(tmp,plan)
            assert links['seed_count']==371 and ledger.total_bytes()==107581
            from ..source_alfred_vix_dense import contract as C
            by={C.key(r):r for r in C.load_plan()}
            assert all(ledger.existing(by[k])['status_kind']=='ACCEPTED' for k in plan['seed_accepted_keys'])
            assert ledger.existing(by[plan['controlled_retry_key']]) is None
        load_plan();assert sha(HERE/'OLD_SEAL.json')==before and not calls
        report=dict(passed=True,recovery_preparation_passed=True,network_collection_authorized=False,
            source_model_admission=False,predictor_admission=False,code_digest=R.code_digest(),
            recovery_plan_sha256=R.plan_sha(),old_seal_sha256=plan['old_seal_sha256'],
            original_failure_result_sha256=plan['original_failure_result_sha256'],
            actual_old_accepted_seed_checked=371,new_schedule=1933,retry=1,never_attempted=1932,
            total_network_attempt_cap=2303,attempts_including_reuse=2305,network_requests=0,results=results)
    finally:socket.socket.connect=original
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: V2 accepted-only seed/explicit retry mapping/budget/reason/closure; HTTP0')

if __name__=='__main__':main()
