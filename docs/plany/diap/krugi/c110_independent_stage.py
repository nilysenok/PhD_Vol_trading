"""Own C110 eight-callback lifecycle over immutable generic RunStore; no loader."""
import json
from pathlib import Path
from c104_artifacts import RunStore,verify as integrity
from c107_independent_metrics import primary

NAMES=('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')
VIEWS=('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')
ORDER=('control_S5','control_S6')+NAMES
MONEY={'positions','dni','trades','ledger','rate','best5_ranking','best5_selected','best5_reduced_days'}
COMMON={'events','decisions','executions','campaigns','clock','modes','mode_states','instructions','trace_positions','source_native','source_common','model_states'}
LEARNED={'samples','paper_days','paper_ledger'}

METRICS={'sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct','ekspoziciya_pct','sdelok_vhodov_v_god',
    'sharpe_ew_252','sharpe_den','skos','kurtosis','n_dnej','let','vhodov','dnej_v_pozicii','bumag_s_vhodami',
    'years','R1','R2','without_best5','removed_best5','deviations','mera'}


def checked_callback(name,callback):
    def run():
        result=callback();expected=set(VIEWS) if name.startswith('control') else {'primary'}
        if set(result['views'])!=expected:raise ValueError('fixed C110 views required')
        for view in result['views'].values():
            if not MONEY.issubset(view['tables']):raise ValueError('complete money evidence required')
        if not name.startswith('control'):
            tables=result['views']['primary']['tables'];required=COMMON|(set() if name.endswith('3') else LEARNED)
            if not required.issubset(tables):raise ValueError('missing C110 scientific evidence')
        return result
    return run


def run_stage(out,callbacks,provenance,*,archive=None,on_start=None,finish_check=None):
    from c110_independent_book import score_result
    if set(callbacks)!=set(ORDER):raise ValueError('exactly eight callbacks required')
    store=RunStore(out,dict(provenance,role='independent',round='C110'))
    if archive:archive(store)
    result=dict(role='independent',names=list(NAMES),controls={},centres={},
        primary_control_view=VIEWS[-1],history_window=['2015-01-01','2021-12-30'])
    try:
        for name in ORDER:
            strategy=name[-2:] if name.startswith('control') else name[:2]
            hook=None if on_start is None else lambda entry,n=name,s=strategy:on_start(n,s,entry)
            manifest=store.evaluate(name,strategy,checked_callback(name,callbacks[name]),
                scorer=lambda payload,s=strategy:score_result(payload,s),on_start=hook)
            if name.startswith('control'):result['controls'][strategy]=manifest
            else:
                m=manifest['views']['primary']['metrics'];baseline=result['controls'][strategy]['views'][VIEWS[-1]]['metrics']
                result['centres'][name]=dict(attempt_id=manifest['attempt_id'],metrics=m,primary_screen=primary(m,baseline,strategy))
        if finish_check:finish_check()
        store.finish(result)
    except BaseException as error:
        store.log('RUN_ERROR',name='run',exception=type(error).__name__,message=str(error))
        raise
    return result


def verify_inventory(out):
    root=Path(out);checked=integrity(root)
    result=json.loads((root/'result.json').read_text())
    if set(result['names'])!=set(NAMES) or set(result['centres'])!=set(NAMES) or set(result['controls'])!={'S5','S6'}:raise ValueError('incomplete C110 result inventory')
    events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    success=[row for row in events if row['status']=='SUCCESS']
    if [row['name'] for row in success]!=list(ORDER) or checked['attempts']!=8:raise ValueError('missing or duplicate attempt')
    views=0
    for row in success:
        manifest=json.loads((root/row['manifest']).read_text());name=row['name']
        expected=set(VIEWS) if name.startswith('control') else {'primary'}
        if set(manifest['views'])!=expected:raise ValueError('missing fixed views')
        for view in manifest['views'].values():
            if not MONEY.issubset(view['artifacts']):raise ValueError('missing money tables')
            if not METRICS.issubset(view['metrics']):raise ValueError('incomplete six+P9+aux metrics')
        views+=len(expected)
        if not name.startswith('control'):
            required=COMMON|(set() if name.endswith('3') else LEARNED)
            if not required.issubset(manifest['views']['primary']['artifacts']):raise ValueError('missing scientific tables')
            m=manifest['views']['primary']['metrics'];baseline=result['controls'][name[:2]]['views'][VIEWS[-1]]['metrics']
            if result['centres'][name]['primary_screen']!=primary(m,baseline,name[:2]):raise ValueError('primary differs from saved metrics')
    if views!=14 or checked['saved_money_views']!=14:raise ValueError('fixed14 monetary views required')
    return dict(checked,c110_inventory='PASS',historical_reruns=0)
