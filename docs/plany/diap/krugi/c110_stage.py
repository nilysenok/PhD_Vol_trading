"""Fixed8 callbacks, immutable selected output; no loader or fits on import."""
import csv
import json
from pathlib import Path
import pandas as pd
from c104_artifacts import RunStore, durable_json, canonical
from c110_book import SourceCache, central_result, control_result, score_result
from c110_provenance import provenance, source_bindings, sha
from c110_registry import append_start
from c110_spec import CENTRES
from c110_summary import primary_screen, fixed_result

ROOT = Path(__file__).resolve().parents[4]


def control_descriptors(path=None):
    path = ROOT/'docs/plany/diap/cel/reestr.csv' if path is None else Path(path)
    result = {}
    with path.open() as stream:
        reader = csv.DictReader(stream)
        if any(key.startswith(('V_', 'V25_', 'V26_')) for key in reader.fieldnames):
            raise ValueError('Control descriptor source must be R-only')
        for row in reader:
            if row['nomer'] in ('1401', '355'):
                strategy = 'S5' if row['nomer'] == '1401' else 'S6'
                if strategy in result:
                    raise ValueError('Duplicated known control descriptor')
                result[strategy] = json.loads(row['opisanie'])
                result[strategy]['razmer'] = 1.
    if set(result) != {'S5', 'S6'}:
        raise ValueError('Missing fixed legacy controls')
    return result


def scored(value, strategy, name, manifests):
    scores = score_result(value, strategy)
    if name in CENTRES:
        metrics = scores['primary']
        metrics['strategy'] = strategy
        control = next(item for item in manifests if item['name'] == 'control_'+strategy)
        metrics['primary_screen'] = primary_screen(metrics,
            control['views']['normalized_cut_fullraw']['metrics'])
    return scores


def validate_frames(full):
    if len(full['bary']) != 17:
        raise ValueError('R producer requires exact17 original instruments')
    for raw in full['bary'].values():
        times = pd.to_datetime(raw.vremya)
        if (times >= pd.Timestamp('2021-12-31')).any() or (times < pd.Timestamp('2014-01-01')).any():
            raise ValueError('R producer cannot accept actual future/pre-warmup inputs')


def run_selected(out, full, standard, original, sources, operations, *, accounting_root=None,
                 control_callback=None, boundary_guard=None):
    validate_frames(full)
    before = provenance(full, standard, original, sources, operations)
    before_sha = canonical(before)
    store = RunStore(Path(out), before)
    manifests, cache = [], SourceCache()
    order = [('control_S5', 'S5'), ('control_S6', 'S6')]+[(name, name[:2]) for name in CENTRES]
    for name, strategy in order:
        def callback(name=name, strategy=strategy):
            if boundary_guard is not None:
                boundary_guard()
            if name.startswith('control_'):
                result = (control_result(full, standard, original, operations[strategy])
                          if control_callback is None else control_callback(strategy))
            else:
                result = central_result(full, name, cache, years=range(2015, 2022))
            after = provenance(full, standard, original, sources, operations)
            if canonical(after) != before_sha:
                raise ValueError('Selected inputs/code/facts/environment changed during callback')
            if boundary_guard is not None:
                boundary_guard()
            return result
        def on_start(start, name=name, strategy=strategy):
            if accounting_root is not None:
                path = Path(accounting_root)/f'prosmotry_c110_778407cf6_author_{strategy}.csv'
                append_start(path, name, start)
        manifest = store.evaluate(name, strategy, callback,
            scorer=lambda value, strategy=strategy, name=name: scored(value, strategy, name, manifests),
            on_start=on_start)
        manifests.append(manifest)
    result = fixed_result(manifests)
    store.finish(result)
    return result
