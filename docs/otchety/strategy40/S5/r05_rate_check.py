"""Small synthetic reconstruction check for both roles. No historical run option."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import pandas as pd

from r05_adapter import HERE, PROJECT, SOURCE, FINANCE, bind, require
from r05_check import pins1734
from r05_nominal import KEYS
from r05_rate_fixture import make
from r05_replay import BUDGET, ROLES, TEMP, bindings, emit, sha
from r05_restore import metadata118, raw1734, restore, verify_rates


def method():
    refs = bindings()
    from c104_provenance import source_closure
    seeds = [Path(__file__).resolve(), HERE/'test_r05_nominal.py', HERE/'RATE_PROTOCOL.md',
             HERE.parent/'R_1734_01.jsonl', SOURCE/'key_rate_2014_2017_primary.md']
    for path in source_closure(seeds, [HERE, SOURCE, FINANCE]):
        refs['files'][str(path.relative_to(PROJECT.parent))] = sha(path)
    refs['pins1734'] = pins1734()
    return refs


def inspect(root, both):
    result = {}
    for role, spec in zip(ROLES, both):
        out = root/role
        require(role == spec['role'] and not list((out/'C118').rglob('*.parquet')),
                'simulated absence of all C118 parquet files')
        views, proof = restore(out/'M10', out/'R1734', out/'C118', **spec)
        expected, view = metadata118(out/'C118', role, spec['pins118'])
        raw = raw1734(out/'R1734', spec['pins1734'])
        steps = verify_rates(raw, expected, view)
        files = {k:v['sha256'] for k,v in view['artifacts'].items()}
        require(len(files)==4 and len(steps)==10 and len(raw)==2921, 'positive projection')
        require(all(sha(out/'writer'/v['path']) == v['sha256']
                    for v in view['artifacts'].values()), 'writer files')
        result[role] = dict(rows={k:len(views[-1][k]) for k in KEYS}, sha256=files,
                            series={k:proof['selected_sources'][k] for k in KEYS},
                            market=proof['full_market'])
    require(result[ROLES[0]] == result[ROLES[1]], 'roles diverged')
    return result[ROLES[0]]


def rejected(root, spec):
    out = root/'repeat'
    positive = raw1734(root/ROLES[0]/'R1734', spec[0]['pins1734'])
    daily = raw1734(out/'R1734', spec[1]['pins1734'])
    pd.testing.assert_series_equal(positive, daily, check_exact=True)
    prov, view = metadata118(out/'C118', 'independent', spec[1]['pins118'])
    require(view['artifacts']['c105_rate_base_nominal']['rows'] == 11, 'missing negative step')
    try:
        verify_rates(daily, prov, view)
    except ValueError as exc:
        require(str(exc) == 'rate_base_nominal shape', 'wrong rejection')
        return dict(identical_calendar=True, reason=str(exc), original_rows=11, candidate_rows=10)
    raise ValueError('missing repeat accepted')


def receipt(root):
    records = {}
    for name in (*ROLES, 'repeat'):
        folder = root/name
        require(folder.resolve() == folder, 'path')
        files = [p for p in folder.rglob('*') if p.is_file()]
        require(sum(p.stat().st_size for p in files) < BUDGET, 'budget')
        for p in files:
            require(p.resolve() == p and p.stat().st_nlink == 1, 'path')
            if 'M10' not in p.parts:
                records[str(p.relative_to(root))] = sha(p)
    return dict(count=len(records), sha256=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())


def check(root, run):
    bind()
    before = method()
    log = root/'wave.jsonl'
    if run:
        require(shutil.disk_usage(PROJECT).free > 5*BUDGET, 'reserve')
        root.mkdir(exist_ok=False, parents=True)
        emit(log, 'START', run_id=root.name, mode='SYNTHETIC', calls=0, sources=before)
        try:
            records = []
            for name in (*ROLES, 'repeat'):
                emit(log, 'INPUT_START', case=name)
                spec = make(root/name, 'independent' if name == 'repeat' else name, name=='repeat')
                emit(log, 'INPUT_DONE', case=name, spec=spec)
                records.append(spec)
            result = inspect(root, records[:2])
            negative = rejected(root, [records[0], records[2]])
            require(method()==before, 'code drift')
            files = receipt(root)
        except BaseException as exc:
            emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR', reason=repr(exc))
            raise
        emit(log, 'SUCCESS', result=result, negative=negative, files=files)
    else:
        entries = list(map(json.loads, log.read_text().splitlines()))
        require([e['status'] for e in entries] == ['START']+['INPUT_START','INPUT_DONE']*3+['SUCCESS']
                and entries[0]['sources'] == before and entries[0]['run_id'] == root.name
                and entries[0]['mode'] == 'SYNTHETIC' and entries[-1]['files'] == receipt(root),
                'unverified input')
        records = [e['spec'] for e in entries if e['status'] == 'INPUT_DONE']
        require(inspect(root, records[:2]) == entries[-1]['result']
                and rejected(root, [records[0], records[2]]) == entries[-1]['negative'], 'replay')
    print(log, sha(log))


if __name__ == '__main__':
    action, name = sys.argv[1:]
    require(action in ('run','verify') and re.fullmatch('rate05_[0-9]{2}', name)
            and TEMP.resolve() == TEMP, 'invalid wave')
    check(TEMP/name, action == 'run')
