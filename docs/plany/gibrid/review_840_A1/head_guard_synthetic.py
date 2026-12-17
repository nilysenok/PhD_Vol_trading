"""Mock independent HEAD gates; opaque temporary fixtures, zero real readers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
from . import head_verify_guard as own
from .process_guard import keys,digest
from models_v2.gl3v.gibrid import a1_head_guard840 as primary,a1_input840 as base


def main():
    try:own.authorize(SimpleNamespace(head_root_authorized=False),'unused')
    except ValueError as exc:assert str(exc)=='INDEPENDENT_A1_HEAD_NOT_GRANTED'
    else:raise AssertionError('default entry open')
    for key in ('Y','rho','outerY','unknown_beta'):assert key not in own.payload_fields()
    with TemporaryDirectory() as name:
        root=Path(name);out=root/'early_840_A1';spec=root/'prospective_840_A1';proof=root/'review_840_A1';native=root/'civil_provider_dev/data'
        for path in (out,spec,proof,native):path.mkdir(parents=True)
        raw=root/'raw';raw.write_bytes(b'ARTIFICIAL_RAW_OPAQUE')
        permit=dict(source_path=str(raw),source_file_sha256=digest(raw));records={}
        def write(path,obj):path.write_text(json.dumps(obj))
        for key in keys():
            path=out/(key+'.npz');path.write_bytes(('ARTIFICIAL_HEAD:'+key).encode())
            records[key]=dict(file=path.name,sha256=digest(path))
        branches=[]
        for tag in ('full','T2019'):
            path=native/(tag+'_civil_issues.jsonl');path.write_bytes(b'ARTIFICIAL_LEDGER_OPAQUE')
            branches.append(dict(branch=tag,append_log_sha256=digest(path)))
        native_manifest=dict(branches=branches)
        write(out/'manifest.json',dict(scope='A1_HEAD_NO_QUALITY',permit=permit,arrays=records,current_Y_reads=0,quality=0,final=0))
        write(out/'RUN_INTENT.json',dict(scope='A1_HEAD_NO_QUALITY',permit=permit))
        for path in (spec/'HEAD_READ_AUTH.json',spec/'HEAD_CALLER_CODE_LOCK.json',proof/'process_validation.json'):write(path,{'fixture':True})
        args=SimpleNamespace(head_root_authorized=True,manifest_sha256=digest(out/'manifest.json'),
            grant_sha256=digest(spec/'HEAD_READ_AUTH.json'),lock_sha256=digest(spec/'HEAD_CALLER_CODE_LOCK.json'),
            process_proof_sha256=digest(proof/'process_validation.json'))
        with patch.object(own,'ROOT',root),patch.object(own,'OUTPUT',out),\
             patch.object(primary,'preflight',return_value=(permit,records,native_manifest)),patch.object(base,'frozen'):
            assert len(own.authorize(args,__file__)[3]['arrays'])==54
            changed=(out/(sorted(records)[-1]+'.npz'),spec/'HEAD_READ_AUTH.json',spec/'HEAD_CALLER_CODE_LOCK.json',
                proof/'process_validation.json',raw,out/'RUN_INTENT.json',native/'full_civil_issues.jsonl',native/'T2019_civil_issues.jsonl')
            count=0
            for path in changed:
                before=path.read_bytes();path.write_bytes(b'ARTIFICIAL_TAMPER')
                try:own.authorize(args,__file__)
                except (ValueError,json.JSONDecodeError):count+=1
                else:raise AssertionError('tamper accepted')
                finally:path.write_bytes(before)
            (out/'CLOSED2019.npz').write_bytes(b'NEVER_DECODE')
            try:own.authorize(args,__file__)
            except ValueError:count+=1
            else:raise AssertionError('closed artifact accepted')
            assert count==9
    print('PASS independent HEAD samegrant/defaultSTOP/whole54/ledgers/9mutations; historical0')


if __name__=='__main__':main()
