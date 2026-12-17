"""Independent A1 HEAD replay. Closed by default; no scorer/current outer Y."""
import argparse
from pathlib import Path
import json
from .head_verify_guard import authorize,INPUT,OUTPUT,payload_fields

DOC=Path(__file__).resolve().parent
FIELDS='tag block h cut end names s query_LJ query_x query_ready civil_s civil_mu civil_reason active rank head_policy train_i train_s train_v train_x train_LJ train_row train_key train_quote_sha query_quote_sha'.split()


def run(args):
    permit,records,native,manifest=authorize(args,__file__)
    import numpy as np
    from . import head_verify_math as math,head_verify_io as io
    from .process_compare import same,features
    native_rows={r['key']:r for r in native['records']}
    anchors={};raw={};artifacts=[];summary=[];solvers=0;native_values=0;civil_values=0
    max_beta=0.;max_gradient=0.;max_rel=0.
    for key in sorted(records):
        with np.load(INPUT/records[key]['file'],allow_pickle=False) as data:
            arrays={name:data[name].copy() for name in FIELDS}
        record=manifest['arrays'][key]
        with np.load(OUTPUT/record['file'],allow_pickle=False) as data:
            assert len(data.files)==len(set(data.files)) and set(data.files)<=payload_fields()
            output={name:data[name].copy() for name in data.files}
        tag,h=str(arrays['tag']),int(arrays['h']);choice,specs,take=math.geometry(arrays)
        assert key==f"{tag}_{str(arrays['block'])}_{h}"
        for name in ('tag','block','h','cut','end','names','s','query_LJ','query_x','query_ready','civil_s','active','rank','head_policy','query_quote_sha'):
            same(output[name],arrays[name])
        assert tuple(output['rules'])==('C840','H840','S840','K840')
        assert str(output['input_file_sha256'])==records[key]['sha256']
        if tag not in anchors:anchors[tag]=io.anchors(native,tag)
        days,issued,ledger_sha=anchors[tag];at=np.searchsorted(days,arrays['civil_s'])
        same(days[at],arrays['civil_s']);civil_lj=issued[io.H.index(h),at]
        same(output['civil_LJ'],civil_lj);assert str(output['issued_anchor_ledger_sha256'])==ledger_sha
        if len(take):
            if tag not in raw:raw[tag]=io.raw_teachers(permit['source_path'],tag)
            ratio,y,lj=io.responses(arrays,take,raw[tag],native_rows)
        else:ratio,y,lj=(np.empty(0) for _ in range(3))
        for name,value in (('fit_r',ratio),('fit_Y',y),('fit_LJ',lj)):np.testing.assert_array_equal(output[name],value)
        selected,params,n,error,gradient=math.fit_and_check(arrays,output,ratio)
        assert selected==choice==record['policy']
        assert record['fitted']==[r for r in ('C','H','S') if bool(output['fitted_'+r])]
        solvers+=n;max_beta=max(max_beta,error);max_gradient=max(max_gradient,gradient)
        ready=arrays['civil_reason']==0;cx=features(arrays['civil_mu'],civil_lj,ready)
        same(output['civil_x'],cx)
        forecast,eta=math.issue(choice,params,civil_lj,cx,ready)
        same(output['civil_forecasts'],forecast,strict=True);same(output['civil_eta'],eta)
        max_rel=max(max_rel,float(np.max(abs((output['civil_forecasts']-forecast)/forecast),initial=0.)))
        sample=np.searchsorted(arrays['civil_s'],arrays['s']);same(arrays['civil_s'][sample],arrays['s'])
        same(civil_lj[sample],arrays['query_LJ'])
        same(output['forecasts'],forecast[:,sample],strict=True);same(output['eta'],eta[:,sample])
        counts,passed=math.support(arrays,forecast[:,sample])
        same(output['support_counts'],counts)
        assert bool(output['actual_support'])==passed==record['actual_support']
        native_values+=output['forecasts'].size;civil_values+=forecast.size
        summary.append(dict(branch=tag,h=h,block=str(arrays['block']),passed=passed))
        artifacts.append(dict(file=record['file'],sha256=record['sha256']))
        print('PASS '+key+' '+choice,flush=True)
    gates=[]
    for tag in ('full','T2019'):
        for h in (1,5,22):
            rows=[r for r in summary if r['branch']==tag and r['h']==h]
            q=[r for r in rows if 'Q' in r['block']];outer=[r for r in rows if 'Q' not in r['block']]
            wins=sum(r['passed'] for r in q)
            gates.append(dict(branch=tag,h=h,quarters=wins,total=len(q),outer=outer[0]['passed'],
                passed=4*wins>=3*len(q) and outer[0]['passed']))
    assert gates==manifest['gates'] and bool(manifest['passed'])==all(r['passed'] for r in gates)
    result=dict(passed=True,files=54,personal=918,solvers=solvers,forecast_values=native_values,
        civil_forecast_values=civil_values,gates=gates,global_support_passed=all(r['passed'] for r in gates),
        raw_S01_selected_targets=True,canonical_h_anchor=True,decoded_decimal_certified=True,
        immutable_process_inputs=True,civil_native_projection=True,C_ONLY_honest=True,
        independent_optimizer='root/trust-exact+mp55',max_beta_error=max_beta,
        max_true_gradient=max_gradient,max_forecast_relative=max_rel,
        current_Y_reads=0,quality=0,final=0,primary_manifest_sha256=args.manifest_sha256,
        head_auth_sha256=args.grant_sha256,head_caller_code_lock_sha256=args.lock_sha256,
        process_proof_sha256=args.process_proof_sha256,artifacts=artifacts)
    path=DOC/'head_validation.json'
    if args.check:
        old=json.loads(path.read_text())
        for name in ('max_beta_error','max_true_gradient','max_forecast_relative'):old.pop(name);result.pop(name)
        assert old==result
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent A1 HEAD54; current outerY/scorer/quality0',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--head-root-authorized',action='store_true')
    for key in ('manifest','grant','lock','process-proof'):parser.add_argument('--'+key+'-sha256',default='')
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args())
