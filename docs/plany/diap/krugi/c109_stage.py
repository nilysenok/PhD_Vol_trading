"""Exactly eight durable C109 callbacks and fourteen immutable money views."""
from c104_artifacts import RunStore
from c109_spec import NAMES

CONTROLS = ('original_unmasked_standard', 'original_cut_standard',
            'normalized_cut_standard', 'normalized_cut_fullraw')
MONEY = {'positions', 'events', 'trades', 'ledger', 'dni', 'rate',
         'best5_ranking', 'best5_selected', 'best5_reduced_days'}
MODEL = {'opportunities', 'paper_campaigns', 'paper_days', 'paper_ledger', 'source_calendar',
         'model_fits', 'model_models', 'model_selected', 'model_trace', 'ridge_moments',
         'model_predictions', 'ranks', 'campaigns', 'decisions', 'states'}
SIX = {'sharpe_ew', 'dohodnost_pct', 'prosadka_pct', 'dolya_pribylnyh_dnej_pct',
       'ekspoziciya_pct', 'sdelok_vhodov_v_god'}
NINE = {'sharpe_den', 'sharpe_ew_252', 'skos', 'kurtosis', 'n_dnej', 'let',
        'vhodov', 'dnej_v_pozicii', 'bumag_s_vhodami'}
SCORES = SIX|NINE|{'years', 'R1', 'R2', 'mera', 'without_best5', 'removed_best5', 'deviations'}


def result_guard(callback, name):
    result = callback()
    wanted = set(CONTROLS) if name.startswith('control_') else {'primary'}
    if set(result.get('views', {})) != wanted:
        raise ValueError('C109 callback view inventory differs from preregistration')
    required = MONEY if name.startswith('control_') else MONEY|MODEL
    for view in result['views'].values():
        if not required.issubset(view.get('tables', {})):
            raise ValueError('C109 callback omitted required money/model evidence')
    return result


def score_guard(result, strategy, scorer):
    if scorer is None:
        from c104_book import score_result
        values = score_result(result, strategy)
    else:
        values = scorer(result, strategy)
    if set(values) != set(result['views']):
        raise ValueError('C109 score/view inventory mismatch')
    if any(not SCORES.issubset(value) for value in values.values()):
        raise ValueError('C109 six+9 metrics/years/AUX/W5 scores missing')
    return values


def stage_body(store, callbacks, scorer, on_start, archive, role, finish_check):
    from c100_reproduce import primary
    if archive is not None:
        archive(store)
    controls, centres = {}, {}
    for name in ('control_S5', 'control_S6', *NAMES):
        strategy = name[-2:] if name.startswith('control_') else name[:2]
        start = None if on_start is None else lambda entry, n=name, s=strategy: on_start(n, s, entry)
        manifest = store.evaluate(name, strategy, lambda n=name: result_guard(callbacks[n], n),
            scorer=lambda result, s=strategy: score_guard(result, s, scorer), on_start=start)
        if name.startswith('control_'):
            controls[strategy] = manifest
        else:
            metrics = manifest['views']['primary']['metrics']
            baseline = controls[strategy]['views']['normalized_cut_fullraw']['metrics']
            centres[name] = dict(attempt_id=manifest['attempt_id'], metrics=metrics,
                                primary_screen=primary(metrics, baseline, strategy))
    result = dict(role=role, names=NAMES, controls=controls, centres=centres,
        primary_control_view='normalized_cut_fullraw', history_window=['2015-01-01', '2021-12-30'])
    if finish_check is not None:
        finish_check()
    store.finish(result)
    return result


def run_stage(out, callbacks, provenance, role='author', *, scorer=None, on_start=None, archive=None, finish_check=None):
    if role not in ('author', 'independent') or set(callbacks) != {'control_S5', 'control_S6', *NAMES}:
        raise ValueError('C109 requires exactly two controls and six fixed callbacks')
    if not all(callable(value) for value in callbacks.values()):
        raise TypeError('C109 callbacks must be explicit callables')
    store = RunStore(out, dict(provenance, role=role), run_id=provenance.get('run_id'))
    try:
        return stage_body(store, callbacks, scorer, on_start, archive, role, finish_check)
    except BaseException as error:
        store.log('RUN_INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit))
                  else 'RUN_ERROR', name='run', exception=type(error).__name__, message=str(error))
        raise
