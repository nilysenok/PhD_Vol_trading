"""Independent actual HEAD841 selected-response/certificate/issue/support audit."""
import argparse,json
from .architecture_head_guard import authorize,HERE,OUT,fields


def run(args):
    permit,records,lineage,manifest,INPUT=authorize(args)
    import numpy as np
    from . import architecture_head_math as math,architecture_head_io as io
    from .architecture_canonical import solve
    raw={};summaries=[];artifacts=[];solvers=0;native_values=0;civil_values=0;maxgradient=0.;maxbeta=0.;maxforecast=0.
    for key,row in sorted(manifest['arrays'].items()):
        with np.load(INPUT/records[key]['file'],allow_pickle=False) as file:source={k:file[k].copy() for k in file.files}
        with np.load(OUT/row['file'],allow_pickle=False) as file:
            assert len(file.files)==len(set(file.files)) and set(file.files)<=fields()
            arrays={k:file[k].copy() for k in file.files}
        for name,val in source.items():np.testing.assert_array_equal(arrays[name],val)
        assert str(arrays['input_file_sha256'])==records[key]['sha256']
        policy=str(source['policy']);assert str(arrays['head_policy'])==policy==row['policy']
        tag=str(source['tag']);betas={};fitted=[]
        expected=[] if policy=='COLD_LJ' else ['A'] if policy=='A_ONLY' else ['A','L','S']
        for rule in ('A','L','S'):
            assert bool(arrays['fitted_'+rule])==(rule in expected)
            if rule not in expected:assert not any(k.startswith(rule+'_') for k in arrays)
        if expected:
            if tag not in raw:raw[tag]=io.raw_teachers(permit['base_input_permit']['source_path'],tag)
            Y,LJ=io.selected(source,lineage,raw[tag]);np.testing.assert_array_equal(arrays['fit_take'],source['take'])
            np.testing.assert_array_equal(arrays['fit_Y'],Y);np.testing.assert_array_equal(arrays['fit_LJ'],LJ)
            for rule in expected:
                problem=math.problem(source,rule,Y,LJ);beta,gradient=math.parameters(arrays,rule,problem)
                reference=np.array(solve(problem),float);error=float(abs(reference-beta).max(initial=0.))
                assert error<=1e-11;maxbeta=max(maxbeta,error);maxgradient=max(maxgradient,gradient)
                betas[rule]=beta;solvers+=1;fitted.append(rule)
        else:
            for name in ('fit_take','fit_Y','fit_LJ'):assert arrays[name].size==0
        assert fitted==row['fitted']
        outputs=math.issuance(source,betas);at=source['query_civil_index']
        for prefix,target in (('query',''),('civil','civil_')):
            expected_output=outputs[prefix]
            for field in ('forecasts','eta'):
                actual=arrays[target+field];wanted=expected_output[field]
                difference=abs(actual-wanted);relative=difference/np.maximum(abs(wanted),1e-300)
                assert difference.max(initial=0.)<=1e-11
                if field=='forecasts':assert relative.max(initial=0.)<=1e-11
                if field=='forecasts':maxforecast=max(maxforecast,float(relative.max(initial=0.)))
            np.testing.assert_array_equal(arrays['query_ready' if prefix=='query' else 'civil_ready'],expected_output['ready'])
        np.testing.assert_array_equal(arrays['forecasts'],arrays['civil_forecasts'][:,at])
        counts,passed=math.support(source,outputs['query']);np.testing.assert_array_equal(arrays['support_counts'],counts)
        assert bool(arrays['actual_support'])==row['actual_support']==passed
        native_values+=arrays['forecasts'].size;civil_values+=arrays['civil_forecasts'].size
        summaries.append(dict(branch=tag,block=str(source['block']),h=int(source['h']),passed=passed))
        artifacts.append(dict(file=row['file'],sha256=row['sha256']));print('PASS independent HEAD841 '+key,flush=True)
    gates=[]
    for tag in ('full','T2019'):
        for h in (1,5,22):
            rows=[r for r in summaries if r['branch']==tag and r['h']==h];quarters=[r for r in rows if 'Q' in r['block']];outer=[r for r in rows if 'Q' not in r['block']][0]
            wins=sum(r['passed'] for r in quarters);gates.append(dict(branch=tag,h=h,quarters=wins,total=len(quarters),outer=outer['passed'],passed=4*wins>=3*len(quarters) and outer['passed']))
    assert gates==manifest['gates'] and bool(manifest['passed'])==all(r['passed'] for r in gates)
    assert len(artifacts)==54 and native_values==308040
    value=dict(scope='OPTIONS841_HEAD_DEV_ONLY',passed=True,global_support_passed=all(r['passed'] for r in gates),files=54,gates=gates,
        primary_manifest_sha256=args.manifest_sha256,head_auth_sha256=permit['head_auth_sha256'],head_caller_code_lock_sha256=permit['head_caller_code_lock_sha256'],
        input_manifest_sha256=permit['input_manifest_sha256'],input_independent_review_sha256=permit['input_independent_review_sha256'],
        original_Decimal40_certified=True,exact_native_selected_responses=True,immutable_input_versions=True,all_civil_native_projection=True,A_ONLY_honest=True,
        solvers=solvers,forecast_values=native_values,civil_forecast_values=civil_values,personal=918,max_true_gradient=maxgradient,max_beta_error=maxbeta,max_forecast_relative=maxforecast,
        current_Y_reads=0,quality=0,final=0,artifacts=artifacts)
    path=HERE/'head_validation.json'
    with path.open('x') as out:json.dump(value,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent HEAD841 54/canonical40+mp55/selectedraw/issue/support; currentY/quality/final0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--head-root-authorized',action='store_true')
    for key in ('manifest','auth','lock','input-proof'):parser.add_argument('--'+key+'-sha256',default='')
    run(parser.parse_args())
