"""Small, generated-only linear 17-book comparison. Separate immutable receipts for two roles."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal

from capital05_panel import panel
from capital05_money import BOOKS, NIGHT, WEIGHT, cash, reference
from capital05_run import write, receipt
from candidate.projection import build, GUARD
from candidate.path import clock, evening, evaluate
from candidate.session import collect
from conditional.wave05 import audit, freeze as old_freeze, PLAN, restore
from r05_adapter import PROJECT, HERE, assemble, fingerprints, require
from r05_replay import ROLES, TEMP, emit, sha
import pandas as pd

BUDGET = 256*1024**2


def freeze():
    refs = old_freeze()
    here = Path(__file__).resolve().parent
    files = [GUARD,*[here/k for k in ('LIMITS.md','METHOD.md','wave.py','features.py',
        'projection.py','support.py','session.py','path.py','test_session.py','test_projection.py',
        'test_support.py')]]
    refs['integrated'] = {str(p.relative_to(PROJECT)):sha(p) for p in files}
    return refs


def compare_saved(root):
    left,right = [restore(root,role) for role in ROLES]
    a,b = next(left),next(right)
    require(a==b,'role inputs')
    lengths = {}
    diagnostics = {}
    for book in PLAN:
        x = next(left)[0]
        y = next(right)[0]
        lengths[book] = [len(t) for t in (x['trades'],y['trades'])]
        if 'opportunity' in x:
            decisions = x['opportunity']
            require(len(decisions)==17*len(pd.bdate_range('2015-01-01','2021-12-30'))
                    and not decisions.duplicated(['ticker','date']).any(),'calendar')
            diagnostics[book] = dict(rows=len(decisions),structural=int(decisions.structural.sum()),
                                     different=int(decisions.diff_signal.sum()),
                                     target=int(decisions.diff_target.sum()),
                                     statuses=decisions.rule.value_counts().to_dict())
    require(len(diagnostics)==16,'decision count')
    result = audit(root)
    return dict(result, lengths=lengths, decisions=diagnostics)


def execute(root, role):
    from c104_artifacts import durable_json
    out = root/role
    out.mkdir()
    log = out/'role.jsonl'
    emit(log, 'BOOT', role=role, mode='SYNTHETIC')
    book = None
    try:
        views = assemble(panel())
        market = views[0]
        src = build(views,role)
        openings = clock(market)
        provenance = fingerprints(views)
        provenance['unit_guard'] = src.report
        durable_json(out/'input.json', provenance)
        emit(log, 'INPUT', sha256=sha(out/'input.json'))
        for book in PLAN:
            emit(log, 'START', book=book)
            if book == 'REF118':
                ref, scores = reference(role, market)
                tables = ref
                dates = evening(ref['events'])
            else:
                lag, name = book.split('_',1)
                if name == 'E_REF':
                    daily, plans, counts = collect(src,int(lag))
                tables, scores = evaluate(market,role,name,daily,dates,openings)
                tables['cash'] = cash(tables['trades'])
                if name in plans:
                    tables['opportunity'] = plans[name]
                if name=='E_REF':
                    tables['units'] = pd.DataFrame.from_dict(counts,orient='index').rename_axis('ticker').reset_index()
                    for k in NIGHT:
                        tables[k] = ref[k].copy()
                    tables['ledger'][['old_x','x','delta_x','fee']] *= WEIGHT
            manifest = write(out/book, tables, scores, book, role)
            require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
                    < BUDGET-65536, 'metadata budget')
            emit(log, 'SUCCESS', book=book, sha256=manifest, trades=len(tables['trades']))
        require(dict(fingerprints(views),unit_guard=src.report)==provenance,'changed inputs')
        emit(log, 'END', role=role)
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',
             book=book, reason=repr(exc))
        raise


def run(root):
    refs = freeze()
    require(shutil.disk_usage(PROJECT).free > 4*BUDGET, 'wave reserve')
    root.mkdir(exist_ok=False, parents=True)
    log = root/'wave.jsonl'
    emit(log, 'START', mode='SYNTHETIC', name=root.name, sources=refs)
    try:
        for role in ROLES:
            execute(root, role)
        files = receipt(root)
        result = compare_saved(root)
        require(files == receipt(root) and refs == freeze(), 'changed evidence')
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR', reason=repr(exc))
        raise
    emit(log, 'SUCCESS', result=result, saved=files)
    return files


def verify(root):
    rows = list(map(json.loads, (root/'wave.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows] == ['START', 'SUCCESS'] and rows[0]['mode'] == 'SYNTHETIC'
            and rows[0]['name'] == root.name and freeze() == rows[0]['sources'], 'invalid run')
    files = receipt(root)
    require(files == rows[1]['saved'] and compare_saved(root) == rows[1]['result'], 'verification changed')
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify'))
    parser.add_argument('name')
    args = parser.parse_args()
    require(re.fullmatch(r'integrated05_[0-9]{2}', args.name) and TEMP.resolve() == TEMP, 'invalid wave')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP / 'numba')
    print((run if args.action == 'run' else verify)(TEMP/args.name))
