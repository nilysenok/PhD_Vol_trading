"""One prospective strict-gradient polish of BOTH immutable successful endpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from .run842_fit import REPO,digest,store
from .run842_forecast import frozen,endpoint_certificate

CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842_POLISH1.json'


def preflight(all_cuts=False):
    c=json.loads(CONFIG.read_text())
    for path in (CONFIG,Path(__file__).resolve(),REPO/c['original_config_path'],REPO/c['old_fit_root']/'FIT_RECEIPT.json'):frozen(path)
    frozen(REPO/c['card_path'])
    if digest(REPO/c['card_path'])!=c['card_sha256']:raise ValueError('842_POLISH_ORIGINAL_CARD_CHANGED')
    original=json.loads((REPO/c['original_config_path']).read_text())
    if digest(REPO/c['original_config_path'])!=c['original_config_sha256']:raise ValueError('842_POLISH_ORIGINAL_CONFIG')
    for field in ('tau','source_endpoints','coverage_start','card_path','card_sha256'):
        if c[field]!=original[field]:raise ValueError('842_POLISH_SCIENTIFIC_SETTING:'+field)
    if c['options']!={**original['options'],'gtol':1e-9}:raise ValueError('842_POLISH_ONLY_GTOL_CHANGED')
    if all_cuts and c['all_cuts_allowed'] is not True:raise PermissionError('842_POLISH_FIRST_TEST_REQUIRED')
    for path,expected in c['runtime_sha256'].items():
        if digest(REPO/path)!=expected:raise ValueError('842_POLISH_RUNTIME_CHANGED:'+path)
    path=REPO/c['old_fit_root']/'FIT_RECEIPT.json'
    if digest(path)!=c['old_fit_receipt_sha256']:raise ValueError('842_POLISH_OLD_FIT_RECEIPT')
    old=json.loads(path.read_text())
    from .adapter842.keys import schedule
    expected={(v['tag'],v['block']) for v in schedule().values()}
    if not old['completed'] or len(old['scopes'])!=18 or {(r['tag'],r['block']) for r in old['scopes']}!=expected:
        raise ValueError('842_POLISH_COMPLETE_OLD18_REQUIRED')
    if len({r['prefix_key'] for r in old['scopes']})!=13:raise ValueError('842_POLISH_OLD13_REQUIRED')
    for row in old['scopes']:
        if row['fit']['path']!='fits/'+row['prefix_key']+'.json':raise ValueError('842_POLISH_OLD_FIT_PATH')
        path=REPO/c['old_fit_root']/row['fit']['path'];frozen(path)
        if digest(path)!=row['fit']['sha256']:raise ValueError('842_POLISH_OLD_ENDPOINT_BYTES')
    runtime=dict(c['runtime_sha256']);runtime[str(Path(__file__).resolve().relative_to(REPO))]=digest(__file__)
    code=sha256(json.dumps(runtime,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return c,digest(CONFIG),code,old


def polish(previous,prepared,tau,options,refiner=None):
    from .centered_step import refine
    from .gradient import evaluate
    from .optimizer_start import location
    endpoint_certificate(previous)
    reference=location(prepared)
    if not np.array_equal(reference,previous['location']):raise ValueError('842_POLISH_OWN_LOCATION_CHANGED')
    results={};refiner=refine if refiner is None else refiner
    for name in ('diagonal','full'):
        point=previous[name];theta=np.asarray(point['theta'],float)
        free=np.r_[np.arange(17),np.arange(35,222)] if name=='diagonal' else np.arange(222)
        checked=evaluate(theta,reference,prepared,tau)
        if not (abs(checked['J']-point['J'])<=options['certificate_atol']+options['certificate_rtol']*abs(checked['J'])
                and np.allclose(checked['gradient'],point['gradient'],atol=options['certificate_atol'],rtol=options['certificate_rtol'])):
            raise ValueError('842_POLISH_ORIGINAL_ENDPOINT_REPLAY')
        if point['iterations']>=options['maxiter'] and abs(checked['gradient'][free]).max()>options['gtol']:
            raise ValueError('842_POLISH_NO_REMAINING_TOTAL_BUDGET')
        # Honest post-convergence refinement: never invent a scipy2 failure.
        result=refiner(point,free,reference,prepared,tau,options)
        strict=evaluate(np.asarray(result['theta']),reference,prepared,tau)
        norm=float(abs(strict['gradient'][free]).max())
        result=dict(result,gradient=strict['gradient'],J=strict['J'],free_gradient_inf=norm,
                    gradient_criterion_met=norm<=options['gtol'],post_convergence_polish=True,
                    terminal_mean=strict['mean'],terminal_covariance=strict['covariance'],terminal_day=prepared.batches[-1].day)
        if not result['passed'] or norm>options['gtol'] or result['iterations']>options['maxiter']:
            return dict(status=name.upper()+'_POLISH_FAILED',passed=False,**results,failed_endpoint=result)
        results[name]=result
    selected='FULL' if results['full']['J']<results['diagonal']['J'] else 'DIAGONAL'
    point=results['full' if selected=='FULL' else 'diagonal']
    return dict(status='COMPLETED',passed=True,**results,selected=selected,selected_theta=point['theta'],selected_J=point['J'],
        location=reference,original_stages_reused=True,spectral=previous['spectral'],
        original_full_start_preserved=True,selection_uses_past_J_only=True,exact_tie_selects_diagonal=True,
        global_minimum_claimed=False,local_minimum_claimed=False,post_convergence_polish=True)


def execute(c,cfgsha,codesha,old,load_source,load_native,all_cuts=False,polisher=polish):
    from .adapter842.plan import prepare
    from .adapter842.keys import schedule
    out=REPO/c['output' if all_cuts else 'first_output'];out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope=c['scope'],config_sha256=cfgsha,code_digest=codesha,all_cuts=all_cuts,
        old_fit_receipt_sha256=c['old_fit_receipt_sha256'],fit_only=True,quality=False,Y_v_LJ_reads=False))
    done={};rows=[]
    try:
        sources={tag:load_source(end) for tag,end in c['source_endpoints'].items()}
        natives={key:load_native(key) for key in schedule()};plan=prepare(sources,natives,cfgsha,codesha)
        store(out/'POTENTIAL54.json',dict(deliveries=plan.deliveries,scopes=plan.scopes,gates=plan.gates,passed=plan.passed))
        if not plan.passed or plan.source_domain_failure:raise ValueError('842_POLISH_POTENTIAL_FAILED')
        (out/'fits').mkdir();ordered=sorted(plan.scopes,key=lambda r:(plan.prefixes[r['prefix_key']].cut,r['tag'],r['block']))
        first=min(p.cut for p in plan.prefixes.values());old_at={(r['tag'],r['block']):r for r in old['scopes']}
        for row in ordered:
            key=row['prefix_key'];p=plan.prefixes[key]
            if not all_cuts and p.cut!=first:continue
            original=old_at[row['tag'],row['block']];old_path=REPO/c['old_fit_root']/original['fit']['path']
            if digest(old_path)!=original['fit']['sha256']:raise ValueError('842_POLISH_OLD_FIT_CHANGED')
            previous=json.loads(old_path.read_text())
            if (previous['prefix_key']!=original['prefix_key'] or previous['config_sha256']!=old['config_sha256']
                    or previous['code_digest']!=old['code_digest'] or previous['source_endpoints']!=c['source_endpoints']):
                raise ValueError('842_POLISH_OLD_VERSION_BINDING')
            for field in ('cut','start','past_digest','counts','active','location','pi','key_counts','civil_counts'):
                if not np.array_equal(getattr(p,field),previous['prefix'][field]):raise ValueError('842_POLISH_PREFIX_CHANGED:'+field)
            if key not in done:
                result=polisher(previous['result'],p.prepared,c['tau'],c['options'])
                summary={field:getattr(p,field) for field in ('cut','start','status','past_digest','counts','active','location','pi','key_counts','civil_counts','all17_Ni22')}
                path=out/'fits'/(key+'.json');store(path,dict(prefix_key=key,prefix=summary,result=result,config_sha256=cfgsha,
                    code_digest=codesha,source_endpoints=c['source_endpoints'],old_fit_sha256=original['fit']['sha256'],quality=False))
                done[key]=dict(path=str(path.relative_to(out)),sha256=digest(path),status=result['status'])
                if not result['passed']:raise ValueError('842_POLISH_NUMERICAL_FAILURE:'+result['status'])
            rows.append(dict(row,fit=done[key],fit_reused=sum(r['prefix_key']==key for r in rows)>0))
            print('POLISH',row['tag'],row['block'],done[key]['status'],flush=True)
        expected=18 if all_cuts else 2
        if len(rows)!=expected or len(done)!=(13 if all_cuts else 1):raise ValueError('842_POLISH_EXACT_SCOPE')
        receipt=dict(scope=c['scope'],completed=True,scopes=rows,unique_prefixes=len(done),delivery_keys=3*len(rows),
            config_sha256=cfgsha,code_digest=codesha,first_test_only=not all_cuts,old_fit_receipt_sha256=c['old_fit_receipt_sha256'],
            independent_ACTUALTRAIN_required=True,independent_ACTUALTRAIN_passed=False,forecasts_emitted=0,current_Y_reads=0,quality=False,final=False)
        store(out/('FIT_RECEIPT.json' if all_cuts else 'FIRST_POLISH_RECEIPT.json'),receipt);return 0
    except BaseException as error:
        store(out/'STOP.json',dict(status='POLISH_STOP_FIRST_FAILURE',reason=str(error),error_type=type(error).__name__,completed_prefixes=done,
            completed_scope_rows=rows,no_restart=True,quality=False,final=False));return 1


def run(root_source_read=False,all_cuts=False):
    if root_source_read is not True:raise PermissionError('842_POLISH_ROOT_GO_REQUIRED')
    c,cfgsha,codesha,old=preflight(all_cuts)
    from .adapter842.readers import source,native_metadata
    return execute(c,cfgsha,codesha,old,lambda end:source(end,root_read_allowed=True),
                   lambda key:native_metadata(key,root_read_allowed=True),all_cuts)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--root-source-read',action='store_true');p.add_argument('--all-cuts',action='store_true');a=p.parse_args()
    if not a.run:print('DEFAULT DENY: POLISH1 first-test preparation; old fits/forecasts remain immutable')
    else:sys.exit(run(a.root_source_read,a.all_cuts))
