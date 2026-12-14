"""Exactly12 durable C128 callbacks/18views. Persist errors before propagation."""
from c104_artifacts import save_table, durable_json, file_sha
from c128_store import RunStore, path_component
from c128_spec import ALL_IDS, strategy_for, views_for, CENTRES, CONTROL_IDS, VIEWS
from c128_summary import fixed_result, primary_screen

MONEY = {'positions', 'events', 'trades', 'ledger', 'dni', 'rate',
         'best5_ranking', 'best5_selected', 'best5_reduced_days'}
TRACE = {'events', 'source_native', 'source_common', 'source_calendar',
         'evening', 'decisions', 'orders'}
SCORES = {'sharpe_ew', 'dohodnost_pct', 'prosadka_pct', 'dolya_pribylnyh_dnej_pct',
    'ekspoziciya_pct', 'sdelok_vhodov_v_god', 'sharpe_den', 'sharpe_ew_252', 'skos',
    'kurtosis', 'n_dnej', 'let', 'vhodov', 'dnej_v_pozicii', 'bumag_s_vhodami',
    'years', 'R1', 'R2', 'mera', 'without_best5', 'removed_best5', 'deviations'}


def partial(store, name, error):
    values = getattr(error, 'c128_partial', None)
    if values is None:
        return
    start = store.current_start
    if start['name'] != name:
        raise ValueError('Foreign partial result')
    attempt = start['attempt_id']
    location = store.root/('partial_'+path_component(name))
    location.mkdir(exist_ok=False)
    artifacts = {}
    for key, value in values.items():
        if hasattr(value, 'to_parquet'):
            artifacts[key] = save_table(value, location/(key+'.parquet'), store.root)
    target = location/'partial_manifest.json'
    durable_json(target, dict(name=name, attempt_id=attempt, run_id=store.run_id,
        provenance_sha256=store.provenance_sha, ticker=getattr(error, 'c128_partial_ticker', None),
        exception=type(error).__name__, message=str(error), artifacts=artifacts))
    store.log('PARTIAL_TRACE', name=name, attempt_id=attempt, manifest=str(target.relative_to(store.root)),
              manifest_sha256=file_sha(target))


def guarded(callback, name, store):
    try:
        result = callback()
        wanted = views_for(name)
        if set(result['views']) != wanted:
            raise ValueError('C128 fixed view inventory changed')
        for view in result['views'].values():
            required = MONEY|TRACE if name not in CONTROL_IDS else MONEY
            if name not in CONTROL_IDS:
                required = required|{'crossings'}
                if name=='C128:REF118-S5':
                    required.add('prior')
                elif name!='C128:REF118-S6':
                    required.add('audit')
            if not required.issubset(view['tables']):
                raise ValueError('C128 missing complete source/action/money evidence')
            if name not in CONTROL_IDS and view['metadata']['policy_id'] != name:
                raise ValueError('Foreign policy')
        return result
    except BaseException as error:
        partial(store, name, error)
        raise


def run_stage(out, callbacks, provenance, role='author', *, scorer=None, on_start=None,
              archive=None, finish_check=None):
    if role not in ('author', 'independent') or set(callbacks) != set(ALL_IDS):
        raise ValueError('C128 requires fixed12 independent callbacks')
    store = RunStore(out, dict(provenance, role=role), run_id=provenance.get('run_id'))
    manifests = []
    if scorer is None:
        from c128_pipeline import score_result
        scorer = score_result
    try:
        if archive is not None:
            archive(store)
        for name in ALL_IDS:
            strategy = strategy_for(name)
            def scored(result, strategy=strategy, name=name):
                values = scorer(result, strategy)
                if set(values) != set(result['views']) or any(not SCORES.issubset(v) for v in values.values()):
                    raise ValueError('C128 missing6+9metrics/years/AUX')
                if name in CENTRES:
                    baseline = next(m for m in manifests if m['name'] == 'C128:CTRL-'+strategy)
                    values['primary']['primary_screen'] = primary_screen(values['primary'],
                        baseline['views'][VIEWS[-1]]['metrics'], strategy)
                return values
            started = None if on_start is None else lambda entry, n=name, s=strategy: on_start(n, s, entry)
            manifests.append(store.evaluate(name, strategy, lambda n=name: guarded(callbacks[n], n, store),
                scorer=scored, on_start=started))
        if finish_check is not None:
            finish_check()
        result = fixed_result(manifests)
        store.finish(result)
        return result
    except BaseException as error:
        store.log('RUN_INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'RUN_ERROR',
                  name='run', exception=type(error).__name__, message=str(error))
        raise
