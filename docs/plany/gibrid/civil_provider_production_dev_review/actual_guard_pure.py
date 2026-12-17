"""Opaque fake grants/whole108/artifact gates; no real source/model imports."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
from . import actual_guard as own
from ..civil_provider_production_dev import guard as primary


def main():
    with TemporaryDirectory() as name:
        root=Path(name);here=root/'civil_provider_production_dev_review';doc=root/'civil_provider_production_dev'
        out=doc/'data';oracle=root/'civil_provider_dev/data';oldproof=root/'civil_provider_dev_review'
        for p in (here,doc,out,oracle,oldproof):p.mkdir(parents=True,exist_ok=True)
        def write(p,x):p.write_text(json.dumps(x))
        raw=root/'raw';raw.write_bytes(b'ARTIFICIAL_RAW_OPAQUE');permit=SimpleNamespace(lock_sha256='1'*64)
        a=[];b=[]
        for key in sorted(primary.expected_keys()):
            for folder,records,label in ((out,a,'NEW:'),(oracle,b,'OLD:')):
                p=folder/(key+'.npz');p.write_bytes((label+key).encode())
                records.append(dict(key=key,file=p.name,sha256=own.digest(p)))
        write(oracle/'manifest.json',dict(records=b))
        write(doc/'SOURCE_CODE_LOCK.json',dict(oracle_manifest_validator_only_sha256=own.digest(oracle/'manifest.json'),
            oracle_records_validator_only={r['key']:r['sha256'] for r in b}))
        branches=[]
        for tag,end in [('full','2016-12-31'),('T2019','2018-12-31')]:
            p=out/(tag+'_clock_teacher_audit.json');write(p,{'fixture':True})
            branches.append(dict(branch=tag,endpoint=end,audit_sha256=own.digest(p)))
        manifest=dict(scope='PRODUCTION_DATED_ROUTER_DEV_PARITY_ONLY',purpose_seal=permit.lock_sha256,
            availability_policy='DATED_DAILYBAR_REPLAY_V1',real_sealed_FrozenLJ_audit_factory=True,
            keys=54,selected_matrices=216,metrics_computed=0,final_panels_read=0,oracle_as_input=False,records=a,branches=branches)
        write(out/'manifest.json',manifest);write(doc/'ROOT_DEV_GRANT.json',{'fixture':True})
        write(oldproof/'actual_validation.json',dict(passed=True,files=54,forecast_values=308040,state_checks=918,
            raw_DEV_physical_calendar=True,immutable_teacher_denominators_checked=True,metrics_computed=0,
            artifacts=[dict(key=r['key'],sha256=r['sha256']) for r in b]))
        write(doc/'SOURCE_COVERAGE.json',dict(source_path=str(raw),source_file_sha256=own.digest(raw)))
        args=SimpleNamespace(actual_root_authorized=True,grant_sha256=own.digest(doc/'ROOT_DEV_GRANT.json'),
            manifest_sha256=own.digest(out/'manifest.json'))
        with patch.object(own,'HERE',here),patch.object(own,'DOC',doc),\
             patch.object(primary,'preflight',return_value=permit),patch.object(primary,'require'),patch.object(primary,'frozen'):
            assert len(own.authorize(args)[2])==54
            changed=(out/(a[-1]['file']),oracle/(b[-1]['file']),doc/'ROOT_DEV_GRANT.json',raw,
                     out/'full_clock_teacher_audit.json',oldproof/'actual_validation.json')
            count=0
            for p in changed:
                before=p.read_bytes();p.write_bytes(b'ARTIFICIAL_TAMPER')
                try:own.authorize(args)
                except (ValueError,AssertionError,json.JSONDecodeError):count+=1
                else:raise AssertionError('tamper accepted')
                finally:p.write_bytes(before)
            (out/'CLOSED2019.npz').write_bytes(b'NEVER_DECODE')
            try:own.authorize(args)
            except AssertionError:count+=1
            else:raise AssertionError('closed artifact accepted')
            assert count==7
    print('PASS independent productionDEV samegrant/whole108/7mutations before numericaldecode')


if __name__=='__main__':main()
