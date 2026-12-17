"""Exact54 fixed841 deep diagnostics, SAME QUALITY release, distinct NPZ output."""
import argparse
from .io_guard import OUT,preflight


def run(check=False):
    evidence,heads,identity,lineage,exposures=preflight(__file__)
    if len(heads)!=54:raise ValueError('841_DEEP_EXACT54_REQUIRED')
    if check:
        if not (OUT/'DEEP_RECEIPT.json').exists():raise ValueError('841_DEEP_NO_COMPLETE_PRIOR_RUN')
    else:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()):raise ValueError('841_DEEP_PRESERVE_PRIOR_ATTEMPT')
    from .io import load
    from .block import analyze
    from .episodes import combine
    from .output import store,compact
    store(OUT/'RUN_INTENT.json',evidence,check,False)
    outputs,summary={},{}
    for key in sorted(heads):
        arrays,head,y,v=load(key,heads[key],identity,lineage,exposures[key])
        result=analyze(arrays,head,y,v)
        result['context']=dict(key=key,cut=str(arrays['cut']),head_sha256=heads[key]['sha256'],
            quality_labels_sha256=exposures[key]['labels_sha256'],
            quality_forecasts_sha256=exposures[key]['forecasts_sha256'])
        result['origin'],result['names'],result['actual_target_dates']=arrays['s'],arrays['names'],v
        outputs[key+'.npz']=store(OUT/(key+'.npz'),compact(result),check)
        # Keep cross-h carriers and per-cut H geometry; no raw training residual matrix.
        summary[key]=dict(rich_projection={k:v for k,v in result['rich_projection'].items()
            if k!='training_residual'},rich_heldout=result['rich_heldout'],contrasts={name:{k:r[k] for k in
            ('target_event_records','source_update_records')} for name,r in result['contrasts'].items()})
        print(('CHECK ' if check else 'DEEP ')+key,flush=True)
    outputs['summary.npz']=store(OUT/'summary.npz',combine(summary),check)
    receipt=dict(scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',evidence=evidence,
        keys=sorted(heads),files=54,outputs_sha256=outputs,extra_fits=0,new_forecasts=0,
        extra_quality_candidates=0,admission_gate_changed=False,significance_computed=0,
        final_panels_read=0,raw_H_moments_pooled=False,format='NUMPY_ARRAYS_PLUS_JSON_METADATA_NO_PICKLE')
    store(OUT/'DEEP_RECEIPT.json',receipt,check,False)
    if {p.name for p in OUT.iterdir()}!=set(outputs)|{'RUN_INTENT.json','DEEP_RECEIPT.json'}:
        raise ValueError('841_DEEP_UNEXPECTED_OUTPUT_FILES')
    print('PASS54 fixed deep packets; no new fit/forecast/candidate/admission',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight','release','check'):mode.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.preflight:
        preflight(__file__);print('PASS SAME QUALITY/deep gate; arrays0')
    else:run(args.check)
