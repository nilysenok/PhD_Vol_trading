"""Separately guarded841 HEAD fit/issue/support; no current labels or quality."""
from hashlib import sha256
import argparse
import json
from .options_head_guard841 import INPUT,OUT,preflight


def intent(permit,check):
    raw=(json.dumps(dict(scope='OPTIONS841_HEAD_NO_QUALITY',permit=permit),indent=2,sort_keys=True)+'\n').encode()
    if check:
        if (OUT/'RUN_INTENT.json').read_bytes()!=raw: raise ValueError('841_HEAD_INTENT_CHANGED')
    else:
        with (OUT/'RUN_INTENT.json').open('xb') as stream: stream.write(raw)


def run(check=False):
    permit,records,lineage=preflight(__file__)
    if check:
        if not (OUT/'manifest.json').exists(): raise ValueError('841_HEAD_NO_COMPLETE54')
    else:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()): raise ValueError('841_HEAD_PRESERVE_PRIOR_ATTEMPT')
    intent(permit,check)
    import numpy as np
    from . import options_head_io841 as io,options_head_issue841 as issuing
    from .options_fit841 import fit
    from .own_lj_io import packet
    from .a1_native840 import expected_keys
    if set(records)!=expected_keys(): raise ValueError('841_HEAD_EXACT54_REQUIRED')
    manifest,summaries={},[]
    for key in sorted(records):
        arrays=io.load(INPUT/records[key]['file'],records[key]['sha256'],key)
        spec=io.specification(arrays); selected={}
        def response():
            selected.update(io.responses(arrays,arrays['take'],lineage))
            return selected
        fitted=fit(spec,response,global_precontrol_passed=True)
        output=issuing.issue(fitted,arrays); counts,passed=issuing.support(arrays,output)
        exported=dict(arrays)
        exported.update(io.serialized(fitted),**output,fit_take=arrays['take'] if selected else np.empty(0,int),
            fit_Y=selected.get('Y',np.empty(0)),fit_LJ=selected.get('LJ',np.empty(0)),
            support_counts=counts,actual_support=np.array(passed),rules=np.array(['A841','L841','S841','K841']),
            input_file_sha256=np.array(records[key]['sha256']))
        raw,path=packet(exported),OUT/(key+'.npz')
        if check:
            if path.read_bytes()!=raw: raise ValueError('841_HEAD_READONLY_REPLAY_DIFFERS:'+key)
        else:
            with path.open('xb') as stream: stream.write(raw)
        policy=str(arrays['policy'])
        manifest[key]=dict(file=path.name,sha256=sha256(raw).hexdigest(),policy=policy,
            actual_support=passed,fitted=[r for r in ('A','L','S') if fitted['fitted'][r]])
        summaries.append(dict(branch=str(arrays['tag']),block=str(arrays['block']),h=int(arrays['h']),passed=passed))
        print(('CHECK ' if check else 'WRITE ')+key+' '+policy,flush=True)
    gates=issuing.gates(summaries)
    value=dict(scope='OPTIONS841_HEAD_NO_QUALITY',permit=permit,arrays=manifest,gates=gates,
        passed=len(manifest)==54 and all(r['passed'] for r in gates),current_Y_reads=0,quality=0,final=0)
    raw=(json.dumps(value,indent=2,sort_keys=True)+'\n').encode()
    if check:
        if (OUT/'manifest.json').read_bytes()!=raw: raise ValueError('841_HEAD_MANIFEST_CHANGED')
    else:
        with (OUT/'manifest.json').open('xb') as stream: stream.write(raw)
    print(f"ACTUAL SUPPORT {sum(g['passed'] for g in gates)}/6; no scoring",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight','run','check'): modes.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.preflight:
        preflight(__file__);print('PASS 841 HEAD gate; no label/array readers invoked')
    else: run(args.check)
