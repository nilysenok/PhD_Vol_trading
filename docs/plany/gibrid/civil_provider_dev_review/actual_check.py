"""Independent actual DEV parity only. Wait for complete primary54 before any reader."""
from pathlib import Path
from hashlib import sha256
import json,sys
HERE=Path(__file__).resolve().parent;DOC=HERE.parent/'civil_provider_dev';ROOT=HERE.parents[3]
sys.path.insert(0,str(DOC))

def check():
    from guard import preflight,require,expected_keys
    permit=preflight();require(permit)
    folder=DOC/'data';assert (folder/'manifest.json').is_file(),'WAIT_COMPLETE_PRIMARY54'
    manifest=json.loads((folder/'manifest.json').read_text());keys=expected_keys()
    assert manifest['scope']=='CIVIL_OWN_LJ_DEV_PARITY_ONLY' and manifest['purpose_seal']==permit.seal_sha256
    assert manifest['keys']==54 and manifest['selected_matrices']==216 and manifest['metrics_computed']==manifest['final_panels_read']==0
    assert manifest['availability_kind']=='SIMULATED_REPLAY_CONTRACT' and manifest['historical_ingestion_evidence'] is False and manifest['oracle_as_input'] is False
    assert len(manifest['records'])==54 and {r['key'] for r in manifest['records']}==keys
    assert {p.stem for p in folder.glob('*.npz')}==keys
    oracle=HERE.parent/'own_lj_dev/data';lock=json.loads((DOC/'SOURCE_CODE_LOCK.json').read_text())
    assert sha256((oracle/'manifest.json').read_bytes()).hexdigest()==lock['oracle_manifest_validator_only_sha256']
    reference=json.loads((oracle/'manifest.json').read_text());assert len(reference['records'])==54 and {r['key'] for r in reference['records']}==keys
    left={r['key']:r for r in manifest['records']};right={r['key']:r for r in reference['records']}
    for key in keys:
        for path,row in [(folder/(key+'.npz'),left[key]),(oracle/(key+'.npz'),right[key])]:
            assert row['file']==key+'.npz' and sha256(path.read_bytes()).hexdigest()==row['sha256']
    # Model/source imports only after independent complete54/wholefile gates above.
    sys.path.insert(0,str(ROOT));import numpy as np
    from models_v2.gl3v.gibrid.screen591 import source
    from raw_check import physical
    from compare import close,forecast,teachers,state
    frames={'full':source('2016-12-31'),'T2019':source('2018-12-31')};cache={}
    for key in sorted(keys):
        tag,block,h=key.split('_')
        with np.load(folder/(key+'.npz'),allow_pickle=False) as a:
            cache[tag,block,int(h)]={name:a[name] for name in ('s','XP','O','T0','R','z16','z19')}
    counts=dict(files=0,forecast_matrices=0,forecast_values=0,bitwise_matrices=0,physical_label_cases=0,state_checks=0,teacher_rows=0);maximum=relative=0.;artifacts=[]
    for key in sorted(keys):
        tag,block,hs=key.split('_');h=int(hs)
        with np.load(folder/(key+'.npz'),allow_pickle=False) as a,np.load(oracle/(key+'.npz'),allow_pickle=False) as b:
            for name in ('tag','block','names','s','h','cut','end'):close(a[name],b[name],0)
            assert str(a['availability_kind'])=='SIMULATED_REPLAY_CONTRACT' and len(a['names'])==17
            physical(frames[tag],a,h);counts['physical_label_cases']+=1
            for name in ('B','XP','T0','L_J'):
                absolute,rel=forecast(a[name],b[name]);maximum=max(maximum,absolute);relative=max(relative,rel)
                counts['forecast_matrices']+=1;counts['forecast_values']+=a[name].size
                counts['bitwise_matrices']+=int(a[name].dtype==b[name].dtype and a[name].tobytes()==b[name].tobytes())
                for row,value in [(left[key],a[name]),(right[key],b[name])]:
                    descriptor=row['forecasts'][name];assert descriptor['shape']==list(value.shape)
                    assert descriptor['sha256']==sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()
            for name in ('O','R','z16','z19','ready16','ready19','mask16','mask19'):close(a[name],b[name])
            for name in sorted(set(a.files)|set(b.files)):
                if name.startswith(('fit16_','fit19_')):assert name in a.files and name in b.files;close(a[name],b[name])
            state(frames[tag],a,b);counts['state_checks']+=17
            counts['teacher_rows']+=teachers(frames[tag],a,b,cache,tag,h)
        counts['files']+=1;artifacts.append(dict(key=key,sha256=left[key]['sha256']))
        print('PASS independent civil DEV',key,flush=True)
    assert counts['files']==54 and counts['forecast_matrices']==216 and counts['forecast_values']==308040 and counts['state_checks']==918
    result=dict(passed=True,scope='CIVIL_DEV_ENGINEERING_PARITY_ONLY',**counts,max_abs=maximum,max_relative=relative,raw_DEV_physical_calendar=True,immutable_teacher_denominators_checked=True,availability_kind='SIMULATED_REPLAY_CONTRACT',historical_ingestion_admission=False,source_model_admission=False,final_admission=False,metrics_computed=0,oracle_as_input=False,artifacts=artifacts)
    target=HERE/'actual_validation.json'
    if target.exists():assert json.loads(target.read_text())==result,'refuse overwrite changed actual result'
    else:
        with target.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print('PASS',counts,maximum,relative)

if __name__=='__main__':
    if '--actual-root-authorized' not in sys.argv:raise SystemExit('STOP: complete primary54 and explicit root authorization required')
    check()
