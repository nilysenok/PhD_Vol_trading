"""Generate and validate restricted input routes using new fixture-only directories."""
from dataclasses import replace
import json
import shutil
import sys
import uuid

import pandas as pd

from r05_adapter import HERE, LIMIT, PAPERS, START, assemble, bind, fingerprints, require
from r05_projection import (AUX, CAMPAIGN, NOMINAL, POLICY, TABLE, digest, reconstruct)
from r05_replay import BUDGET, ROLES, TEMP, bindings, emit, sha
from r05_synthetic import fixture


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        require(f.write(content) == len(content), 'short write')
    return digest(content)


def original(case):
    source = fixture(case)
    # A repeated nominal observation must survive the round trip, even if the
    # calendar is unchanged by deleting it.
    steps = source.rate_base_nominal.copy()
    steps.loc[pd.Timestamp('2016-01-01')] = steps.iloc[-1]
    return replace(source, rate_base_nominal=steps)


def make_prices(directory, selected):
    for ticker, x in selected.original_raw.groupby('ticker'):
        y = x.drop(columns='ticker').rename(columns={'vremya': 'timestamp'})
        extra = y.iloc[:2].copy()
        extra['timestamp'] = [START - pd.Timedelta(minutes=10), LIMIT]
        extra['open'] = -1.
        raw = pd.concat([extra.iloc[:1], y, extra.iloc[1:]], ignore_index=True)
        write(directory / (ticker + '.parquet'), raw.to_parquet(index=False))


def make_aux(directory, selected):
    from s5_1734_r_artifacts import canonical
    from s5_1734_r_independent_inputs import save_selected
    folder = directory / 'selected'
    folder.mkdir(parents=True)
    refs = {name: dict(selected_sha256='0'*64) for name in ['rate', *(f'M10_{p}' for p in PAPERS)]}
    refs['goals'] = {}
    for key in AUX:
        value = getattr(selected, 'original_dividends' if key == 'dividends' else key)
        refs[key] = save_selected(folder, key, value)
    proof = dict(inputs={}, market_sha256='1'*64,
                 selected_sha256={k: v['selected_sha256'] for k, v in refs.items() if k != 'goals'})
    raw = canonical(dict(selected_refs=refs, input_proof=proof))
    return dict(inputs=write(directory / 'inputs.json', raw), manifest=write(folder / 'manifest.json', raw))


def make_ref(directory, role, steps, expected):
    from c104_artifacts import canonical, save_table
    from c102_provenance import digest as selected_digest
    def encoded(obj):
        return canonical(obj).encode() + b'\n'
    key = uuid.uuid4().hex
    run = uuid.uuid4().hex
    folder = directory / (CAMPAIGN + '_' + key)
    (folder / 'primary').mkdir(parents=True)
    table = pd.DataFrame(dict(date=steps.index, nominal_rate=steps.to_numpy()))
    file = save_table(table, folder / 'primary' / (TABLE + '.parquet'), directory)
    schema = dict(name=steps.name, index_name=steps.index.name, dtype=str(steps.dtype),
                  sha256=selected_digest(steps))
    origin = dict(expected, role=role, round='C118')
    shared = dict(run_id=run, provenance_sha256=digest(canonical(origin).encode()))
    pins = write(directory / 'provenance.json', encoded(dict(shared, provenance=origin)))
    stamp = dict(shared, name=POLICY, strategy='S5', attempt_id=key)
    # Extra payload must never escape the rate projection.
    view = dict(artifacts={TABLE: file, 'positions': dict(path='unavailable')},
                metadata=dict(rate_evidence_schema={NOMINAL: schema}),
                metrics={'unrelated': ['synthetic', '} { [', dict(garbage=17)]})
    manifest = encoded(dict(stamp, views=dict(primary=view)))
    pin = write(folder / 'manifest.json', manifest)
    first = encoded(dict(stamp, status='START'))
    last = encoded(dict(stamp, status='SUCCESS', manifest=folder.name + '/manifest.json',
                        manifest_sha256=pin))
    return pins, write(directory / 'lifecycle.jsonl', first + last)


def prepare(directory, role):
    selected = original('positive')
    expected = fingerprints(assemble(selected))
    make_prices(directory / 'M10', selected)
    pins1734 = make_aux(directory / 'R1734', selected)
    pins118 = make_ref(directory / 'C118', role, selected.rate_base_nominal, expected)
    return dict(pins1734=pins1734, pins118=pins118, role=role), expected


def project_tree(directory, spec):
    return reconstruct(directory / 'M10', directory / 'R1734', directory / 'C118', **spec)


def inventory(root):
    return {str(p.relative_to(root)): sha(p) for role in ROLES
            for p in sorted((root / role).rglob('*')) if p.is_file() and 'M10' not in p.parts}


def sources():
    files = [HERE / name for name in ('r05_projection.py', 'r05_input_check.py', 'INPUT_PROTOCOL.md',
                                      'test_r05_projection.py')]
    from r05_adapter import SOURCE
    from c104_provenance import source_closure
    extra = source_closure([SOURCE / 's5_1734_r_independent_inputs.py'])
    return dict(base=bindings(), input_sha={p.name: sha(p) for p in files + list(extra)})


def run(root):
    bind()
    require(shutil.disk_usage(HERE).free > 4 * BUDGET, 'disk reserve')
    root.mkdir(exist_ok=False, parents=True)
    log = root / 'wave.jsonl'
    before = sources()
    emit(log, 'START', mode='SYNTHETIC', run_id=root.name, code=before)
    try:
        for role in ROLES:
            directory = root / role
            emit(log, 'ROLE_START', role=role)
            spec, expected = prepare(directory, role)
            views, seen = project_tree(directory, spec)
            require(seen == expected, 'expected input proof')
            size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
            require(size < BUDGET and shutil.disk_usage(root).free >= 2*BUDGET, 'budget')
            emit(log, 'ROLE_DONE', spec=spec, bytes=size, rows=len(views[-1]['original_raw']),
                 fingerprints=seen)
        require(sources() == before, 'sources changed')
        files = inventory(root)
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR', reason=repr(exc))
        raise
    emit(log, 'SUCCESS', auxiliary_files=files)


def verify(root):
    bind()
    lines = list(map(json.loads, (root / 'wave.jsonl').read_text().splitlines()))
    require([r['status'] for r in lines] == ['START', 'ROLE_START', 'ROLE_DONE',
                                             'ROLE_START', 'ROLE_DONE', 'SUCCESS'], 'lifecycle')
    require(lines[0]['code'] == sources() and lines[0]['mode'] == 'SYNTHETIC'
            and lines[0]['run_id'] == root.name and inventory(root) == lines[-1]['auxiliary_files'],
            'changed proof')
    for role, begin, end in zip(ROLES, lines[1::2], lines[2::2]):
        require(begin['role'] == role == end['spec']['role'], 'role mismatch')
        views, observed = project_tree(root / role, end['spec'])
        require(len(views[-1]['original_raw']) == end['rows'] == 10812 and
                observed == end['fingerprints'] == lines[2]['fingerprints'], 'replay changed')
    print('Two generated R projections agree, 10812 bounded rows each')


if __name__ == '__main__':
    import re
    require(len(sys.argv) == 3 and sys.argv[1] in ('run', 'verify')
            and re.fullmatch('input05_[0-9]+', sys.argv[2]) and TEMP.resolve() == TEMP, 'invalid command')
    home = TEMP / sys.argv[2]
    require(home.resolve() == home, 'invalid synthetic home')
    (run if sys.argv[1] == 'run' else verify)(home)
