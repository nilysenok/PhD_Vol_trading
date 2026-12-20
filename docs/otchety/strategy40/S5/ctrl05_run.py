"""1401, artificial full coverage only. No path to historical registry or markets."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys

import numpy as np
import pandas as pd

from capital05_panel import panel
from r05_adapter import (HERE, SOURCE, FINANCE, PROJECT, TRADE, PAPERS, PRICES, assemble,
                         fingerprints, require)
from r05_replay import (BUDGET, EPS, ROLES, TEMP, bindings, emit, persist, receipts, sha)

NAME = 'C118:CTRL-S5'
VIEWS = ('original_unmasked_standard', 'original_cut_standard',
         'normalized_cut_standard', 'normalized_cut_fullraw')
DESCRIPTOR = SOURCE/'c131_generated_descriptors.json'
PIN = '0205b070e2dafff65868fd876640c17fa2360c0be0e726ef1ae1af4f2e2c6207'


def methods():
    pins = bindings()
    from c104_provenance import source_closure
    require(sha(DESCRIPTOR) == PIN, 'immutable descriptor')
    paths = [Path(__file__).resolve(), HERE/'CTRL_PROTOCOL.md', HERE/'CAPITAL_PROTOCOL.md', DESCRIPTOR]
    for f in source_closure(paths, [HERE, SOURCE, FINANCE]):
        pins['files'][str(f.relative_to(PROJECT.parent))] = sha(f)
    return pins


def market_fixture():
    selected = panel()
    prices = selected.original_raw
    date = prices.loc[prices.vremya < TRADE, 'vremya'].max().normalize()
    hours = pd.Timedelta(hours=11)
    mask = (prices.vremya.dt.normalize() == date) & (prices.vremya >= date+hours)
    require(mask.sum() == 49*17, 'warmup signal coverage')
    prices.loc[mask, PRICES] = [130.,131.,129.,130.]
    prices.loc[mask, 'volume'] = 3000.
    return assemble(selected)


def execute(root, role):
    from c104_artifacts import durable_json
    if role == 'author':
        import c118_pipeline as impl
    else:
        import c118_independent_pipeline as impl
    out = root/role
    out.mkdir()
    log = out/'role.jsonl'
    emit(log, 'BOOT', role=role, kind='SYNTHETIC')
    try:
        views = market_fixture()
        meta = fingerprints(views)
        desc = json.loads(DESCRIPTOR.read_bytes())['S5']
        require(desc['strategiya']=='S5' and desc['razmer']==1, 'operation')
        source = dict(data=meta, operation=desc)
        durable_json(out/'inputs.json', source)
        emit(log, 'START', policy=NAME, input_sha256=sha(out/'inputs.json'))
        result = impl.callbacks(*views[:3], {'S5':desc})[NAME]()
        require(tuple(result['views']) == VIEWS and fingerprints(views) == meta, 'control view contract')
        scores = impl.score_result(result, 'S5')
        saved = {}
        for tag in VIEWS:
            folder = out/tag
            folder.mkdir()
            view = result['views'][tag]
            files = {k:persist(folder,k,v) for k,v in sorted(view['tables'].items())}
            saved[tag] = dict(artifacts=files, metrics=scores[tag], metadata=view['metadata'])
        durable_json(out/'manifest.json', dict(kind='SYNTHETIC', role=role, name=NAME, views=saved))
        require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < BUDGET-65536,
                'role budget')
        emit(log, 'SUCCESS', sha256=sha(out/'manifest.json'))
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR', reason=repr(exc))
        raise


def close(a, b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=EPS,equal_nan=False)


def load_role(root, role):
    from c104_artifacts import verify_table
    from c109_inputs import verify_input_proof
    from c107_independent_metrics import metrics
    from c118_compare import numeric
    from c102_provenance import digest
    from c105_savedrates import KEYS
    folder = root/role
    rows = list(map(json.loads, (folder/'role.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows] == ['BOOT','START','SUCCESS']
            and rows[0]['role']==role and rows[0]['kind']=='SYNTHETIC' and rows[1]['policy']==NAME
            and rows[1]['input_sha256']==sha(folder/'inputs.json')
            and rows[2]['sha256']==sha(folder/'manifest.json'),'control lifecycle')
    source = json.loads((folder/'inputs.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    require(manifest['kind']=='SYNTHETIC' and manifest['name']==NAME and manifest['role']==role
            and set(manifest['views'])==set(VIEWS)
            and source['operation']==json.loads(DESCRIPTOR.read_text())['S5'], 'manifest')
    result = {}
    for tag in VIEWS:
        view = manifest['views'][tag]
        items = view['artifacts']
        home = folder/tag
        require(all(k.isidentifier() and v['path']==k+'.parquet' for k,v in items.items())
                and {p.name for p in home.iterdir()}=={r['path'] for r in items.values()}, 'inventory')
        t = {k:verify_table(home, r) for k,r in items.items()}
        meta = view['metadata']
        verify_input_proof(t['positions'],meta['input_arrays'],rates=t['rate'],calendar=t['source_calendar'])
        require(meta['potential_events']=='unavailable_public_E_API' and t['events'].empty,
                'no internal events')
        for k in KEYS:
            x, schema = t['c105_'+k], meta['rate_evidence_schema'][k]
            series = pd.Series(x.nominal_rate.to_numpy(),index=pd.DatetimeIndex(x.date).rename(
                               schema['index_name']), name=schema['name'])
            require(digest(series)==schema['sha256']==source['data']['selected_sources'][k],
                    'rate evidence')
        day = 'rate_base_calendar' if tag.startswith('original') else 'rate_adjusted_calendar'
        cal = t['c105_'+day].set_index('date').nominal_rate
        rate = t['rate'].set_index('date').rate
        np.testing.assert_array_equal(rate, cal.loc[rate.index])
        market = dict(stavka=rate,bumagi=list(PAPERS))
        numeric(metrics(market,t,'S5'), view['metrics'], 'saved '+tag)
        pos, log = t['positions'], t['ledger']
        old = pos.groupby('ticker').position.shift(fill_value=0.)
        transitions = pos.loc[old != pos.position]
        require(np.array_equal(transitions.ticker, log.ticker)
                and np.array_equal(transitions.vremya, log.timestamp)
                and np.array_equal(transitions.position, log.x)
                and np.array_equal(old.loc[transitions.index], log.old_x), 'ledger')
        close(log.fee, np.abs(log.x-log.old_x)*.0005)
        close(t['dni'].komissiya.sum(), log.fee.sum())
        result[tag] = (t,view['metrics'])
    return result, source


def check_transition(books):
    original, cut, normal, full = [books[tag][0]['positions'] for tag in VIEWS]
    tail = extended = 0
    for p in PAPERS:
        a,b,c,d = [f.loc[f.ticker == p].set_index('vremya').position for f in (original,cut,normal,full)]
        require(a.index.equals(b.index) and a.index.equals(c.index) and a.index.isin(d.index).all(),
                'raw/standard coverage')
        after = a.index.searchsorted(TRADE)
        expected = a.copy()
        expected.iloc[:after] = 0.
        if a.iloc[after-1] != 0:
            stop = after
            while stop < len(a) and a.iloc[stop] != 0:
                stop += 1
            expected.iloc[after:stop] = 0.
            tail += stop-after
        pd.testing.assert_series_equal(expected, b, check_exact=True)
        require(not c.loc[c.index<TRADE].any() and not d.loc[d.index<TRADE].any(), 'non-flat warmup')
        lifted = c.reindex(d.index,method='ffill').fillna(0.)
        pd.testing.assert_series_equal(lifted,d,check_exact=True)
        extended += int((d.loc[~d.index.isin(c.index)] != 0).sum())
    return dict(cut_tail_rows=int(tail), active_extra_rows=extended)


def inspect(root):
    from c118_compare import numeric
    (left, first), (right, second) = [load_role(root, r) for r in ROLES]
    require(first==second and check_transition(left)==check_transition(right),'role input or transfer')
    report = {}
    for tag in VIEWS:
        a, b = left[tag][0], right[tag][0]
        require(set(a)==set(b), 'inventory')
        numeric(left[tag][1],right[tag][1],tag)
        delta = 0.
        for key in sorted(a):
            if key=='events':
                continue
            columns = set(a[key])
            if key=='ledger':
                columns.remove('reason')
            require(columns <= set(b[key]) and len(a[key])==len(b[key]), 'columns '+key)
            for column in sorted(columns):
                x,y = a[key][column],b[key][column]
                if column in ('net','eksp','rezultat','fee','komissiya','oborot'):
                    close(x,y)
                    delta = max(delta, np.max(np.abs(x.to_numpy()-y.to_numpy()),initial=0.))
                else:
                    pd.testing.assert_series_equal(x,y,check_exact=True,check_dtype=False,
                                                   obj=tag+'.'+key+'.'+column)
        report[tag] = dict(trades=len(a['trades']), transitions=len(a['ledger']),
                           removed=len(a['best5_selected']), net=float(a['dni'].net.sum()/17),
                           rows=len(a['positions']), max_delta=float(delta), tables=len(a),
                           sharpe=left[tag][1]['sharpe_ew'], w5=left[tag][1]['without_best5'])
    return dict(check_transition(left), views=report)


def inventory(root):
    require(root.resolve()==root and all(not p.is_symlink() and (p.is_dir() or p.stat().st_nlink==1)
                                        for p in root.rglob('*')), 'tree')
    files = receipts(root)
    return dict(count=len(files), sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())


def check(action, root):
    methods_before = methods()
    log = root/'wave.jsonl'
    if action=='run':
        require(shutil.disk_usage(PROJECT).free > 4*BUDGET,'reserve')
        root.mkdir(exist_ok=False,parents=True)
        emit(log,'START',mode='SYNTHETIC',run_id=root.name,sources=methods_before)
        try:
            for role in ROLES:
                execute(root,role)
            result = inspect(root)
            files = inventory(root)
            require(methods()==methods_before,'method drift')
        except BaseException as exc:
            emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc))
            raise
        emit(log,'SUCCESS',result=result,files=files)
    else:
        rows = list(map(json.loads, log.read_text().splitlines()))
        require([r['status'] for r in rows]==['START','SUCCESS'] and rows[0]['mode']=='SYNTHETIC'
                and rows[0]['sources']==methods_before and rows[0]['run_id']==root.name
                and rows[1]['files']==inventory(root),'proof changed')
        result = inspect(root)
        require(rows[1]['result']==result, 'recheck')
    print(json.dumps(result,sort_keys=True))


if __name__ == '__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,name = sys.argv[1:]
    require(action in ('run','verify') and re.fullmatch('ctrl05_[0-9]{2}',name) and
            TEMP.resolve()==TEMP,'invalid wave')
    check(action,TEMP/name)
