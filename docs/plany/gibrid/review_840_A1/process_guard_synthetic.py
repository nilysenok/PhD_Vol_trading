"""Mock grant/manifest/hash gates, using opaque temporary fixture bytes only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json,sys
from . import process_guard as guard
from models_v2.gl3v.gibrid import a1_input840 as gate


def main():
    with TemporaryDirectory() as name:
        repo=Path(name);root=repo/'docs/plany/gibrid';primary=root/'early_840_A1_inputs'
        native=root/'civil_provider_dev/data';spec=root/'prospective_840_A1';review=root/'review_840_A1'
        for path in (primary,native,spec,review):path.mkdir(parents=True)
        raw=repo/'raw';raw.write_bytes(b'ARTIFICIAL_RAW_OPAQUE')
        permit=dict(scope='A1_OWN_RAW_DEV_ONLY',endpoints=['2016-12-31','2018-12-31'],
            source_path=str(raw),source_file_sha256=guard.digest(raw))
        def write(path,value):path.write_text(json.dumps(value))
        for path in (spec/'READ_AUTH.json',spec/'SOURCE_CODE_LOCK.json',review/'numeric_validation.json'):write(path,{'fixture':True})
        nrows=[];records={}
        for key in sorted(guard.keys()):
            np=native/(key+'.npz');np.write_bytes(('NATIVE:'+key).encode())
            nrows.append(dict(key=key,file=np.name,sha256=guard.digest(np)))
            pp=primary/(key+'.npz');pp.write_bytes(('PRIMARY:'+key).encode())
            records[key]=dict(file=pp.name,sha256=guard.digest(pp))
        write(native/'manifest.json',dict(records=nrows))
        native_sha=guard.digest(native/'manifest.json')
        manifest=dict(scope='A1_OWN_RAW_DEV_PROCESS_ONLY',permit=permit,arrays=records,
            native_manifest_sha256=native_sha,head_fit=0,current_Y_reads=0,quality=0,final=0)
        write(primary/'manifest.json',manifest)
        intent=dict(scope='A1_OWN_RAW_DEV_PROCESS_ONLY',permit=permit,native_manifest_sha256=native_sha,
            endpoints=permit['endpoints'],purpose='PROCESS_AND_PRECONTROL_NO_HEAD_OR_QUALITY')
        write(primary/'RUN_INTENT.json',intent)
        args=SimpleNamespace(process_root_authorized=True,manifest_sha256=guard.digest(primary/'manifest.json'),
            grant_sha256=guard.digest(spec/'READ_AUTH.json'),lock_sha256=guard.digest(spec/'SOURCE_CODE_LOCK.json'),
            numeric_review_sha256=guard.digest(review/'numeric_validation.json'))
        with patch.object(guard,'REPO',repo),patch.object(guard,'ROOT',root),\
             patch.object(gate,'preflight',return_value=permit),patch.object(gate,'frozen'):
            assert len(guard.authorize(args,__file__)[2])==54
            cases=0
            for path in (primary/(sorted(records)[-1]+'.npz'),native/(sorted(records)[-1]+'.npz'),
                         spec/'READ_AUTH.json',spec/'SOURCE_CODE_LOCK.json',review/'numeric_validation.json',raw,
                         primary/'RUN_INTENT.json'):
                before=path.read_bytes();path.write_bytes(b'ARTIFICIAL_TAMPER')
                try:guard.authorize(args,__file__)
                except (ValueError,json.JSONDecodeError):cases+=1
                else:raise AssertionError('tamper accepted')
                finally:path.write_bytes(before)
            extra=primary/'CLOSED2019.npz';extra.write_bytes(b'NEVER_DECODE')
            try:guard.authorize(args,__file__)
            except ValueError:cases+=1
            else:raise AssertionError('extra closed artifact accepted')
            assert cases==8
    print('PASS independent process fake grant/whole108/intent/8mutations; array/source reads0')


if __name__=='__main__':main()
