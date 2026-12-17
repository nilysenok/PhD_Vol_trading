"""Committed old DEV oracle: validator-only, after all primary54 outputs exist."""
from hashlib import sha256
import json
from .guard import require,DOC,ROOT,expected_keys,frozen

def forecast_errors(np,a,b):
    if a.shape!=b.shape or not(np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)).all():raise ValueError('forecast shape/finite/positive')
    error=np.abs(a-b);absolute=float(np.max(error,initial=0.));relative=float(np.max(error/np.abs(b),initial=0.))
    if absolute>1.e-11 or relative>1.e-11:raise ValueError('absolute AND relative parity required')
    return absolute,relative

def validate(permit):
    require(permit)
    import numpy as np
    lock=json.loads((DOC/'SOURCE_CODE_LOCK.json').read_text());primary=DOC/'data'
    manifest_path=primary/'manifest.json'
    if not manifest_path.exists():raise ValueError('primary manifest before any oracle payload')
    left=json.loads(manifest_path.read_text())
    if left['purpose_seal']!=permit.lock_sha256 or left['keys']!=54 or left['oracle_as_input'] is not False:raise ValueError('primary purpose/scope')
    oracle=ROOT/'docs/plany/gibrid/civil_provider_dev/data';meta=oracle/'manifest.json';frozen(meta)
    if sha256(meta.read_bytes()).hexdigest()!=lock['oracle_manifest_validator_only_sha256']:raise ValueError('oracle manifest SHA')
    right=json.loads(meta.read_text());aidx={r['key']:r for r in left['records']};bidx={r['key']:r for r in right['records']}
    if set(aidx)!=expected_keys() or set(bidx)!=expected_keys() or len(left['records'])!=54 or len(right['records'])!=54:raise ValueError('DEV54 domain')
    if {k:r['sha256'] for k,r in bidx.items()}!=lock['oracle_records_validator_only']:raise ValueError('oracle54 artifact identity')
    matrices=scalars=bitwise=features=states=teachers=0;maximum=relative_max=0.
    for key in sorted(aidx):
        lp=primary/(key+'.npz');rp=oracle/(key+'.npz')
        if sha256(lp.read_bytes()).hexdigest()!=aidx[key]['sha256'] or sha256(rp.read_bytes()).hexdigest()!=bidx[key]['sha256']:raise ValueError('primary/oracle payload SHA')
        with np.load(lp,allow_pickle=False) as a,np.load(rp,allow_pickle=False) as b:
            for name in ('names','s','cut','end','h'):np.testing.assert_array_equal(a[name],b[name])
            for name in ('B','XP','T0','L_J'):
                absolute,relative=forecast_errors(np,a[name],b[name]);matrices+=1;scalars+=a[name].size
                bitwise+=int(a[name].dtype==b[name].dtype and a[name].tobytes()==b[name].tobytes())
                maximum=max(maximum,absolute);relative_max=max(relative_max,relative)
            for name in ('O','R','z16','z19','ready16','ready19','mask16','mask19'):
                if a[name].dtype.kind in 'fc':np.testing.assert_allclose(a[name],b[name],atol=1.e-11,rtol=1.e-11,equal_nan=True)
                else:np.testing.assert_array_equal(a[name],b[name])
                features+=1
            for name in ('bank16_s','bank16_v','bank16_i','bank19_s','bank19_v','bank19_i','bank16_sourceblock','bank19_sourceblock'):
                np.testing.assert_array_equal(a[name],b[name]);teachers+=1
            for name in ('bank16_z','bank16_rho','bank19_z','bank19_rho','bank16_denominator','bank19_denominator','state_parameters','state_at_query'):
                np.testing.assert_allclose(a[name],b[name],atol=1.e-11,rtol=1.e-11);states+=1
            for name in sorted(set(a.files)&set(b.files)):
                if name.startswith(('fit16_','fit19_')):
                    if a[name].dtype.kind in 'fc':np.testing.assert_allclose(a[name],b[name],atol=1.e-11,rtol=1.e-11)
                    else:np.testing.assert_array_equal(a[name],b[name])
            ids=a['bank19_i'];count=np.bincount(ids,minlength=17)
            np.testing.assert_array_equal(a['bank19_weight'],1./(17*count[ids]) if len(ids) else np.empty(0))
    if matrices!=216 or scalars!=308040:raise ValueError('DEV216/308040 domain')
    result=dict(passed=True,scope='PRODUCTION_DATED_ROUTER_DEV_PARITY_ONLY',keys=54,matrices=matrices,scalars=scalars,
        bitwise_matrices=bitwise,max_abs=maximum,max_relative=relative_max,feature_checks=features,state_checks=states,
        teacher_key_checks=teachers,metrics_computed=0,final_panels_read=0,oracle_as_input=False,final_admission=False)
    output=DOC/'DEV_PARITY.json'
    with output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print('PASS: new dated00/09 DEV54/216/308040; no quality metrics/final/oracle input')
