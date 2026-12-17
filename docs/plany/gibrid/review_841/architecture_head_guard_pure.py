"""HEAD841 gate mutations on temporary opaque fixtures; no response decoder."""
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
from . import architecture_head_guard as own
from models_v2.gl3v.gibrid import options_head_guard841 as primary,a1_input840 as base


def main():
    with TemporaryDirectory() as name:
        root=Path(name);doc=root/'prospective_841';out=root/'early_841_heads';here=root/'review_841';inputs=root/'early_841_inputs'
        for p in (doc,out,here,inputs):p.mkdir()
        def write(p,x):p.write_text(json.dumps(x))
        def opaque(p,data):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return own.digest(p)
        permit=dict(scope='OPTIONS841_HEAD_DEV_ONLY');records={};heads={};lineage={'records':{}}
        from models_v2.gl3v.gibrid.a1_native840 import expected_keys
        for key in expected_keys():
            record={}
            for label in ('native835','civil_native','legacy_private_active'):
                relative=label+'/'+key+'.npz';h=opaque(root/relative,(label+key).encode());record[label]=dict(path=relative,sha256=h)
            lineage['records'][key]=record;p=out/(key+'.npz');h=opaque(p,('HEAD'+key).encode());heads[key]=dict(file=p.name,sha256=h)
            records[key]=dict(file=p.name,sha256='AlreadyPrimaryGateChecked')
        code=here/'code.py';h=opaque(code,b'FAKE_CODE')
        write(here/'architecture_HEAD_PREPARATION.json',dict(source_sha256={'review_841/code.py':h}))
        for p in (doc/'HEAD_READ_AUTH.json',doc/'HEAD_CALLER_CODE_LOCK.json',here/'INPUT_ACTUAL_VALIDATION.json'):write(p,{'fixture':True})
        write(out/'manifest.json',dict(scope='OPTIONS841_HEAD_NO_QUALITY',permit=permit,arrays=heads,current_Y_reads=0,quality=0,final=0))
        write(out/'RUN_INTENT.json',dict(scope='OPTIONS841_HEAD_NO_QUALITY',permit=permit))
        args=SimpleNamespace(head_root_authorized=True,auth_sha256=own.digest(doc/'HEAD_READ_AUTH.json'),
            lock_sha256=own.digest(doc/'HEAD_CALLER_CODE_LOCK.json'),input_proof_sha256=own.digest(here/'INPUT_ACTUAL_VALIDATION.json'),manifest_sha256=own.digest(out/'manifest.json'))
        with patch.object(own,'ROOT',root),patch.object(own,'OUT',out),patch.object(own,'HERE',here),patch.object(primary,'DOC',doc),patch.object(primary,'INPUT',inputs),\
             patch.object(primary,'preflight',return_value=(permit,records,lineage)),patch.object(base,'frozen'):
            assert len(own.authorize(args)[3]['arrays'])==54
            paths=[out/(sorted(heads)[-1]+'.npz'),doc/'HEAD_READ_AUTH.json',doc/'HEAD_CALLER_CODE_LOCK.json',code,
                   here/'INPUT_ACTUAL_VALIDATION.json',root/lineage['records'][sorted(heads)[-1]]['civil_native']['path'],out/'RUN_INTENT.json']
            passed=0
            for p in paths:
                old=p.read_bytes();p.write_bytes(b'TAMPER')
                try:own.authorize(args)
                except (AssertionError,ValueError,json.JSONDecodeError):passed+=1
                else:raise AssertionError('tamper accepted')
                finally:p.write_bytes(old)
            (out/'CLOSED2019.npz').write_bytes(b'NEVER_DECODE')
            try:own.authorize(args)
            except AssertionError:passed+=1
            else:raise AssertionError('closed extra accepted')
            assert passed==8
    print('PASS HEAD841 sameauth/whole54/inputproof+source lineage+8mutations; decoder0')


if __name__=='__main__':main()
