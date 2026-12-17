"""Whole-input/opaque-lineage gate mutations; temporary fake bytes only."""
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
from . import architecture_input_guard as own
from models_v2.gl3v.gibrid import options_guard841 as primary,a1_input840 as base


def main():
    with TemporaryDirectory() as name:
        root=Path(name);doc=root/'prospective_841';out=root/'early_841_inputs';doc.mkdir();out.mkdir()
        def write(p,x):p.write_text(json.dumps(x))
        def opaque(p,data):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return own.digest(p)
        raw=root/'raw';rawsha=opaque(raw,b'RAW_OPAQUE');rows={};records={}
        from models_v2.gl3v.gibrid.a1_native840 import expected_keys
        for key in expected_keys():
            record={}
            for label in ('native835','civil_native','legacy_private_active'):
                relative=label+'/'+key+'.npz';h=opaque(root/relative,(label+key).encode())
                record[label]=dict(path=relative,sha256=h)
            rows[key]=record;p=out/(key+'.npz');h=opaque(p,('INPUT'+key).encode());records[key]=dict(file=p.name,sha256=h)
        ledgers={}
        for tag in ('full','T2019'):
            relative=tag+'.jsonl';h=opaque(root/relative,b'LEDGER_OPAQUE');ledgers[tag]=dict(path=relative,sha256=h)
        lp=doc/'NATIVE_LINEAGE_IDENTITY.json';write(lp,dict(records=rows,ledgers=ledgers))
        for p in (doc/'INPUT_READ_AUTH.json',doc/'SOURCE_CODE_LOCK.json'):write(p,{'fixture':True})
        permit=dict(scope='OPTIONS841_DEV_INPUT_ONLY',lineage_manifest_path=str(lp),source_path=str(raw),source_file_sha256=rawsha)
        write(out/'manifest.json',dict(scope=permit['scope'],permit=permit,arrays=records,head_fit=0,current_Y_reads=0,quality=0,final=0))
        write(out/'RUN_INTENT.json',dict(scope=permit['scope'],permit=permit,purpose='SOURCE_GEOMETRY_NO_HEAD_OR_QUALITY'))
        args=SimpleNamespace(input_root_authorized=True,auth_sha256=own.digest(doc/'INPUT_READ_AUTH.json'),
            lock_sha256=own.digest(doc/'SOURCE_CODE_LOCK.json'),lineage_sha256=own.digest(lp),manifest_sha256=own.digest(out/'manifest.json'))
        with patch.object(own,'ROOT',root),patch.object(own,'OUT',out),patch.object(primary,'DOC',doc),\
             patch.object(primary,'preflight',return_value=permit),patch.object(base,'frozen'):
            assert len(own.authorize(args)[1]['arrays'])==54
            paths=[out/(sorted(records)[-1]+'.npz'),doc/'INPUT_READ_AUTH.json',doc/'SOURCE_CODE_LOCK.json',lp,raw,
                   root/rows[sorted(rows)[-1]]['legacy_private_active']['path'],root/'full.jsonl',out/'RUN_INTENT.json']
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
            assert passed==9
    print('PASS841 independent samegrant/whole54+lineage+9mutations; decoder0')


if __name__=='__main__':main()
