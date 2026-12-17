"""ONE root-authorized fixed DEEP841 actual audit; same completed QUALITY."""
import argparse,json
from .architecture_deep_guard import authorize,HERE,OUT,digest


def expected(a,h,y,v):
    from .architecture_deep_math import analyze
    from .architecture_deep_rich import rich
    result=analyze(a,h,y,v);projection,moment,defined=rich(a,y,h['forecasts'][1],result['original_weights'],result['original_mask'])
    result.update(rich_projection=projection,rich_heldout=moment,feature_defined=defined)
    return result


def run(args):
    receipt,heads,lineage,exposures=authorize(args)
    from .architecture_deep_io import load,decode,compare
    from .architecture_deep_summary import combine
    blocks={};artifacts=[]
    for key,row in sorted(heads.items()):
        a,h,y,v=load(key,row,lineage,exposures[key]);result=expected(a,h,y,v)
        summaries={name:{k:r[k] for k in ('target_event_records','source_update_records')} for name,r in result['contrasts'].items()}
        blocks[key]=dict(rich_projection=result['rich_projection'],rich_heldout=result['rich_heldout'],contrasts=summaries)
        result['contrasts']={name:{k:value for k,value in record.items() if k not in ('target_event_records','source_update_records')} for name,record in result['contrasts'].items()}
        result.update(context=dict(key=key,cut=str(a['cut']),head_sha256=row['sha256'],quality_labels_sha256=exposures[key]['labels_sha256'],quality_forecasts_sha256=exposures[key]['forecasts_sha256']),origin=a['s'],names=a['names'],actual_target_dates=v)
        compare(decode(OUT/(key+'.npz')),result,key)
        artifacts.append(dict(file=key+'.npz',sha256=receipt['outputs_sha256'][key+'.npz']));print('PASS independent DEEP841 '+key,flush=True)
    compare(decode(OUT/'summary.npz'),combine(blocks),'summary')
    proof=dict(scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',passed=True,files=54,contrasts=7,groupings=6,
        deep_receipt_sha256=args.receipt_sha256,quality_auth_sha256=args.quality_auth_sha256,quality_receipt_sha256=args.quality_receipt_sha256,io_code_lock_sha256=args.io_lock_sha256,
        profile_scale_linear_convex=True,refit_cap_identity=True,H30_ownpast_CDF_FULLXL_original_XS_tau=True,original_M17_coverage=True,source_target_episode_identity=True,concentration=True,
        extra_fits=0,new_forecasts=0,extra_quality_candidates=0,significance_computed=0,final_panels_read=0,admission_gate_changed=False,artifacts=artifacts,summary_sha256=receipt['outputs_sha256']['summary.npz'])
    path=HERE/'architecture_DEEP_ACTUAL_VALIDATION.json'
    with path.open('x') as out:json.dump(proof,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent DEEP841 all54+summary/fixed7contrasts/H30/coverage/episodes; no new fit/forecast')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--deep-root-authorized',action='store_true')
    for key in ('receipt','quality-auth','quality-receipt','io-lock'):parser.add_argument('--'+key+'-sha256',default='')
    run(parser.parse_args())
