"""Cross-check only the pinned positive C131 bridge. No market or trading runner."""
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from r05_adapter import (START, END, PROJECT, HERE, Selected, assemble, bind,
                         compare_input_proofs, fingerprints, require)
from r05_projection import (AUX, FIELDS, NOMINAL, TABLE, aux1734, digest, pinned, prices, project)

LOG = HERE.parent / 'S6/preflight/ref-positive-02.jsonl'
PIN = 'f49eb7a963f6bc17e5e2c667082376008dfc30ad995b56e6c81f4d8ccf82e928'
HOME = PROJECT / 'data/run/strategy40/S6/bridge-74168ydx'
REF = 'C118:S6-1'
COLS = ('positions dni trades rate best5_selected best5_ranking best5_reduced_days '
        'orders ledger decisions events evening crossings').split()


def read(root, item):
    raw = pinned(root, item['path'], item['sha256'])
    frame = pd.read_parquet(BytesIO(raw))
    require(len(frame) == item['rows'] and list(frame) == item['columns'], 'table')
    return frame[item.get('input_columns', list(frame))]


def events(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def check_role(log, role, raw, aux):
    root, origin = HOME / role, HOME / 'generated' / role
    by_role = [r for r in log if r.get('role') == role]
    setup, published, reference = [next(r for r in by_role if r['event'] == e)
                                   for e in ('SETUP_DONE', 'PUBLISHED', 'REFERENCE')]
    paths = {str(f.relative_to(root)) for f in root.rglob('*') if f.is_file()}
    require(paths == set(published['files']), 'tree changed')
    for name, pin in published['files'].items():
        pinned(root, name, pin)
    require(sum(name.endswith('.parquet') for name in paths) == 232, 'inventory')
    old = json.loads(pinned(origin, 'provenance.json', setup['pins'][0]))['provenance']
    require(old['synthetic'] is True and old['role'] == role, 'scope')
    lifecycle = [json.loads(line) for line in pinned(origin, 'lifecycle.jsonl', setup['pins'][1]).splitlines()]
    success, = [e for e in lifecycle if e['status'] == 'SUCCESS' and e['name'] == REF]
    manifest = pinned(origin, success['manifest'], success['manifest_sha256'])
    rate_info = project(manifest, [('views', 'primary', 'artifacts', TABLE),
                                   ('views', 'primary', 'metadata', 'rate_evidence_schema', NOMINAL)])
    record = read(origin, rate_info[TABLE])
    stamp = rate_info[NOMINAL]
    steps = pd.Series(record.nominal_rate.to_numpy(), name=stamp['name'],
                      index=pd.DatetimeIndex(record.date, name=stamp['index_name']))
    cal = steps.reindex(pd.date_range(START, END), method='ffill')
    evidence = fingerprints(assemble(Selected(raw.copy(), aux['dividends'].copy(),
                                             aux['index_days'], aux['index_bars'], steps, cal)))
    compare_input_proofs(evidence, old)
    selected = root / 'selected'
    sources = json.loads((selected / 'sources.json').read_bytes())
    require(all(sources['inputs'][k] == evidence[k] for k in FIELDS if k != 'rate_view')
            and sources['manifest'] == digest(manifest), 'C131 binding')
    runs = events(selected / 'lifecycle.jsonl')
    calls = [r['start'] for r in by_role if r['event'] == 'CALL']
    require(len(calls) == 8 and calls == [e for e in runs if e['status'] == 'START'], 'callbacks')
    require([e['status'] for e in runs] == ['RUN_START'] + ['START', 'SUCCESS']*8 + ['RUN_SUCCESS'],
            'C131 lifecycle')
    last = next(r for r in runs if r['status'] == 'SUCCESS' and r['name'] == 'C131:REF118-S6')
    recent = json.loads(pinned(selected, last['manifest'], last['manifest_sha256']))['views']['primary']
    # Compare only after both published roles are listed. Both sides are pinned synthetic outputs.
    original = json.loads(manifest)['views']['primary']
    n = 0
    for name in COLS:
        left, right = read(origin, original['artifacts'][name]), read(selected, recent['artifacts'][name])
        pd.testing.assert_frame_equal(left, right, check_exact=True, check_dtype=False)
        n += len(left)
    require(n == reference['rows'] == 96908, 'REF')
    return dict(role=role, rows=n, files=len(paths), tables=len(COLS), candidate=evidence['candidate_raw_digest'])


def main():
    bind()
    require(digest(LOG.read_bytes()) == PIN and HOME.resolve() == HOME, 'fixture pin')
    log = events(LOG)
    require(log[0]['scope'] == 'generated' and log[-1]['event'] == 'PASS'
            and next(r for r in log if r['event'] == 'FIXTURES')['root'] == str(HOME)
            and max(i for i, r in enumerate(log) if r['event'] == 'PUBLISHED') <
            min(i for i, r in enumerate(log) if r['event'] == 'REFERENCE'), 'order')
    base = HOME / 'generated'
    folder = base / '1734'
    pins = dict(inputs=digest((folder / 'inputs.json').read_bytes()),
                manifest=digest((folder / 'selected/manifest.json').read_bytes()))
    aux, raw = aux1734(folder, pins), prices(base / 'M10')
    for role in ('author', 'independent'):
        print(json.dumps(check_role(log, role, raw, aux), sort_keys=True))


if __name__ == '__main__':
    main()
