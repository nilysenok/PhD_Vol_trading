"""Own C109 lifecycle and full saved-only verification; shared immutable RunStore."""
import json
from pathlib import Path
import c104_artifacts as artifacts
from c109_independent_book import score_result,primary
from c109_independent_saved_money import REQUIRED_METRICS,verify_money

NAMES=tuple(f'S{s}-{m}' for s in (5,6) for m in (1,2,3))
VIEWS=('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')
ORDER=('control_S5','control_S6')+NAMES
MONEY={'positions','events','trades','ledger','dni','rate','best5_ranking','best5_selected','best5_reduced_days','source_calendar'}
REQUIRED=MONEY|{'opportunities','paper_campaigns','paper_days','paper_ledger','source_calendar',
    'model_fits','model_models','model_selected','model_trace','ridge_moments','model_predictions',
    'campaigns','decisions','states','ranks'}


def _wrapped(callback,name):
    def evaluate():
        value=callback();expected=set(VIEWS) if name.startswith('control') else {'primary'}
        if set(value['views'])!=expected:
            raise ValueError('fixed C109 view inventory required')
        for view in value['views'].values():
            if not (MONEY if name.startswith('control') else REQUIRED).issubset(view['tables']):
                raise ValueError('complete C109 financial/semantic tables required')
            if 'input_arrays' not in view['metadata']:
                raise ValueError('selected raw input value/schema proof required')
        return value
    return evaluate


def run_stage(out,callbacks,provenance,role='independent',*,scorer=None,on_start=None,archive=None,finish_check=None):
    if set(callbacks)!=set(ORDER) or role!='independent':
        raise ValueError('independent exact8callback contract')
    scorer=score_result if scorer is None else scorer
    store=artifacts.RunStore(out,dict(provenance,role=role,contract='C109'))
    result=dict(role=role,names=list(NAMES),controls={},centres={},primary_control_view=VIEWS[-1],
                history_window=['2015-01-01','2021-12-30'])
    try:
        if archive:
            archive(store)
        for name in ORDER:
            strategy=name[-2:] if name.startswith('control') else name[:2]
            start=None if on_start is None else lambda entry,n=name,s=strategy:on_start(n,s,entry)
            manifest=store.evaluate(name,strategy,_wrapped(callbacks[name],name),
                scorer=lambda value,s=strategy:_score(scorer,value,s),on_start=start)
            if name.startswith('control'):
                result['controls'][strategy]=manifest
            else:
                measured=manifest['views']['primary']['metrics']
                control=result['controls'][strategy]['views'][VIEWS[-1]]['metrics']
                result['centres'][name]=dict(attempt_id=manifest['attempt_id'],metrics=measured,
                    primary_screen=primary(measured,control,strategy))
        if finish_check:
            finish_check()
        store.finish(result)
    except BaseException as error:
        store.log('RUN_ERROR',name='run',exception=type(error).__name__,message=str(error));raise
    return result


def _score(scorer,result,strategy):
    measured=scorer(result,strategy)
    if set(measured)!=set(result['views']) or any(not REQUIRED_METRICS.issubset(m) for m in measured.values()):
        raise ValueError('full6+9/year/AUX score schema required')
    return measured


def leaf(out):
    out=Path(out)
    if (out/'selected').is_dir():
        artifacts.verify(out)
        return out/'selected'
    return out


def payloads(out):
    root=leaf(out);events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    return root,{e['name']:json.loads((root/e['manifest']).read_text()) for e in events if e['status']=='SUCCESS'}


def verify(out,require_complete=True):
    root=leaf(out);base=artifacts.verify(root,require_complete=require_complete)
    if base['status']!='PASS':
        return base
    provenance=json.loads((root/'provenance.json').read_text())['provenance']
    _input_boundary(provenance,root)
    result=json.loads((root/'result.json').read_text());_,records=payloads(root)
    if list(records)!=list(ORDER) or base['attempts']!=8 or base['saved_money_views']!=14:
        raise ValueError('C1098/14 lifecycle incomplete/duplicated')
    if result.get('role') not in ('author','independent') or set(result['names'])!=set(NAMES):
        raise ValueError('C109 role/centre contract corrupt')
    for name,manifest in records.items():
        expected=set(VIEWS) if name.startswith('control') else {'primary'}
        if set(manifest['views'])!=expected:
            raise ValueError('registered monetary view omitted')
        for view in manifest['views'].values():
            tables={k:artifacts.verify_table(root,r) for k,r in view['artifacts'].items()}
            candidate=name in NAMES
            if not (REQUIRED if candidate else MONEY).issubset(tables):
                raise ValueError('missing C109 semantic/money evidence')
            metadata=view.get('metadata',{})
            _selected_inputs(tables,metadata)
            verify_money(tables,view['metrics'],name[:2] if candidate else name[-2:],metadata,candidate)
            if candidate:
                from c109_independent_saved import verify_candidate
                years=metadata.get('policy_years')
                if years!=list(range(2015,2022)) and provenance.get('synthetic') is not True:
                    raise ValueError('R driver requires seven fixed2015..2021 years')
                report=verify_candidate(tables,name,policy_years=years,source_end=None if provenance.get('synthetic') is True else '2021-12-30')
                for field in ('bundle_states','head_states','bundle_requests','model_requests','actual_trained_heads'):
                    if metadata.get(field)!=report[field]:
                        raise ValueError('request/state/trained-head count metadata corrupt')
                control=result['controls'][name[:2]]['views'][VIEWS[-1]]['metrics']
                if result['centres'][name]['primary_screen']!=primary(view['metrics'],control,name[:2]):
                    raise ValueError('saved primary gate changed')
    return dict(base,role=result['role'],c109_semantics='PASS',callbacks=8,views=14,historical_reruns=0)


def _selected_inputs(tables,metadata):
    from c109_inputs import verify_input_proof
    proof=metadata.get('input_arrays')
    if not proof:
        raise ValueError('saved selected input schema/value proof omitted')
    verify_input_proof(tables['positions'],proof,rates=tables['rate'],calendar=tables.get('source_calendar'))


def _input_boundary(provenance,root):
    if provenance.get('synthetic') is True:
        return
    from c109_independent_run import FACTS
    if not set(FACTS).issubset(provenance.get('contract_sha256',{})) or not provenance.get('selected_sources'):
        raise ValueError('actual selected source/fact evidence missing')
    rate=provenance.get('rate_view',{})
    if rate.get('view_id')!='C105_CBR_EFFECTIVE_2014_V1' or rate.get('units')!='annual_fraction' or len(rate.get('selected_hashes',{}))!=4:
        raise ValueError('actual corrected base/adjusted nominal/calendar rate proof missing')
    events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    archives=[e for e in events if e['status']=='SOURCE_SNAPSHOTS']
    if len(archives)!=1:
        raise ValueError('actual immutable source/input snapshots missing/duplicate')
    expected=dict(provenance['code_sha256'],**provenance['contract_sha256'])
    if set(archives[0]['artifacts'])!=set(expected)|{'synthetic_proof'}:
        raise ValueError('incomplete/foreign immutable source inventory')
    for path,digest in expected.items():
        if archives[0]['artifacts'].get(path,{}).get('sha256')!=digest:
            raise ValueError('archived source/fact differs from frozen proof')
    auth=archives[0]['artifacts']['synthetic_proof']
    if json.loads(artifacts.within(root,auth['path']).read_text())!=provenance.get('authorization'):
        raise ValueError('archived root GO/proof differs from declared authorization')
