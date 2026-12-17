"""Pure preparation of future1296 independent audit, before any real decoder."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import reserve_actual_default_pure as D,reserve_actual_gate_pure as G,reserve_actual_t_pure as T,reserve_actual_packet_pure as P,reserve_actual_flow_pure as F
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3]
RUNTIME=('reserve_reference.py','reserve_actual.py','reserve_actual_gate.py','reserve_actual_inputs.py','reserve_actual_tables.py','reserve_actual_t.py')
TESTS=('reserve_actual_prep.py','reserve_actual_default_pure.py','reserve_actual_gate_pure.py','reserve_actual_t_pure.py','reserve_actual_packet_pure.py','reserve_actual_flow_pure.py')
def sha(p):return sha256(p.read_bytes()).hexdigest()
def check():
    with patch.object(socket,'socket',side_effect=AssertionError('network forbidden')):tests={n:m.check() for n,m in [('default',D),('metadata_gate',G),('physical_t',T),('packet',P),('full_fake_flow',F)]}
    return dict(passed=True,preparation_only=True,component='INDEPENDENT_FROZEN_QUALITY841_AUDITOR',runtime_sha256={n:sha(HERE/n) for n in RUNTIME},test_sha256={n:sha(HERE/n) for n in TESTS},tests=tests,
        counter_before=227246,planned_ledger=1296,counter_after_if_release=228542,counter_updated=False,actual_source_RV_reads=0,actual_HEAD_arrays=0,actual_Y_reads=0,actual_quality_reads=0,actual_execution_authorized=False,
        raw_t_authority='same future QUALITY grant with raw_t_diagnostic_allowed true; DEV2014-2016/2018 only',production_metrics_imported=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'reserve_ACTUAL_PREPARATION.json'
    if a.check:assert target.read_bytes()==raw
    else:target.write_bytes(raw)
    print('PASS pure future1296 auditor gates/fullflow/packet/physicalt; actualdata0')
if __name__=='__main__':main()
