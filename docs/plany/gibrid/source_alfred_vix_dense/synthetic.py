"""Offline-only full source collector acceptance. No HTTP or model activity."""
import json,socket
from pathlib import Path
from .contract import HERE,PLAN_SHA,load_plan,code_digest,code_seal
from . import synthetic_gates,synthetic_flow,synthetic_admission,synthetic_transport


def main():
    calls=[];original=socket.socket.connect
    def no_network(self,address):
        calls.append(str(address));raise AssertionError('unexpected network in synthetic suite')
    socket.socket.connect=no_network
    try:
        plan=load_plan()
        require_counts=(len(plan)==2304 and sum(r['action']=='REUSE_VERIFIED_EXACT' for r in plan)==2)
        assert require_counts
        result=dict(passed=True,collector_preparation_passed=True,network_collection_authorized=False,
            request_plan_sha256=PLAN_SHA,code_digest=code_digest(),source_code_sha256=code_seal(),
            plan_keys=len(plan),reuse=2,proposed_requests=2302,
            gates=synthetic_gates.run(),flow=synthetic_flow.run(),admission=synthetic_admission.run(),
            transport=synthetic_transport.run(),
            network_calls=len(calls),source_model_admission=False,predictor_admission=False)
        assert not calls
    finally:socket.socket.connect=original
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: offline collector gates/interruptions/budgets; network/model admission false')

if __name__=='__main__':main()
