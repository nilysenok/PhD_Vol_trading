"""Small, generated-only linear 17-book comparison. Separate immutable receipts for two roles."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal

from capital05_panel import panel
from capital05_money import BOOKS, reference
from capital05_run import write, receipt, freeze as old_freeze
from capital05_audit import audit_book, compare_books, contribution, size_only
from conditional.matrix05 import daily, evaluate
from r05_adapter import PROJECT, HERE, assemble, fingerprints, require
from r05_replay import BUDGET, ROLES, TEMP, emit, sha, parity

ORDER = ('E_REF',*BOOKS[:-1])
PLAN = ('REF118',*(str(lag)+'_'+name for lag in (2,3) for name in ORDER))


def freeze():
    refs = old_freeze()
    here = Path(__file__).resolve().parent
    files = [here/'PLAN.md', HERE/'CONDITIONAL01.md', HERE.parent/'S5_CONDITIONAL_REVIEW.md',
             *sorted(here.glob('*.py'))]
    refs['conditional'] = {str(p.relative_to(PROJECT)):sha(p) for p in files}
    return refs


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
        provenance = fingerprints(views)
        durable_json(out/'input.json', provenance)
        emit(log, 'INPUT', sha256=sha(out/'input.json'))
        for book in PLAN:
            emit(log, 'START', book=book)
            if book == 'REF118':
                ref, scores = reference(role, market)
                tables = ref
            else:
                lag, name = book.split('_',1)
                if name == 'E_REF':
                    context = daily(market, role, int(lag))
                tables, scores = evaluate(market, role, name, context, ref)
            manifest = write(out/book, tables, scores, book, role)
            require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
                    < BUDGET-65536, 'metadata budget')
            emit(log, 'SUCCESS', book=book, sha256=manifest, trades=len(tables['trades']))
        require(fingerprints(views) == provenance, 'changed inputs')
        emit(log, 'END', role=role)
    except BaseException as exc:
        emit(log, 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',
             book=book, reason=repr(exc))
        raise


def restore(root, role):
    from c104_artifacts import verify_table
    out = root/role
    rows = list(map(json.loads, (out/'role.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows] == ['BOOT', 'INPUT'] + ['START', 'SUCCESS']*len(PLAN)
            + ['END'] and rows[0]['role'] == role == rows[-1]['role']
            and rows[0]['mode'] == 'SYNTHETIC' and rows[1]['sha256'] == sha(out/'input.json'),
            'role lifecycle')
    require({p.name for p in out.iterdir()} == set(PLAN) | {'role.jsonl', 'input.json'},
            'role inventory')
    yield json.loads((out/'input.json').read_text())
    for i, book in enumerate(PLAN):
        folder = out/book
        a,b = rows[2*i+2:2*i+4]
        require(a['book'] == b['book'] == book and b['sha256'] == sha(folder/'manifest.json'),
                'manifest pin')
        manifest = json.loads((folder/'manifest.json').read_text())
        items = manifest['artifacts']
        require(manifest['book'] == book and manifest['role'] == role and
                all(k.isidentifier() and v['path'] == k+'.parquet' for k,v in items.items()) and
                {p.name for p in folder.iterdir()} == {v['path'] for v in items.values()} |
                {'manifest.json'} and items['trades']['rows'] == b['trades'], 'inventory')
        yield {k:verify_table(folder, r) for k,r in items.items()}, manifest['scores']


def audit(root):
    roles = [restore(root, r) for r in ROLES]
    require(next(roles[0])==next(roles[1]),'role inputs')
    refs = [next(g) for g in roles]
    match = parity((*refs[0], {}), (*refs[1], {}))
    summary, contrasts, maximum = {},{},0.
    for lag in (2,3):
        kept = {}
        for name in ORDER:
            records = [next(g) for g in roles]
            maximum = max(maximum,compare_books(*records))
            for (tables,score), (base,_) in zip(records,refs):
                info = audit_book(tables,score)
                filled = tables['requests'].loc[tables['requests'].entry.notna()]
                require(set(zip(filled.ticker,filled.entry,filled.exit))==
                        set(zip(tables['trades'].ticker,tables['trades'].vhod,tables['trades'].vyhod))
                        and len(filled)==len(tables['trades']),'request ledger')
                if name=='E_REF':
                    size_only(base,tables)
                    require(len(filled)==119 and filled.night.all(),'evening control')
            summary[f'{lag}_{name}'] = info
            kept[name] = {k:records[0][0][k] for k in ('trades','dni','rate')}
        pairs = [('A','AD'),('B','BP'),('C','CQ'),('AD','AI'),('C','CM'),('CM','AI')]
        pairs += [('E_'+x,'E_'+y) for x,y in pairs]
        pairs.extend((x,'E_REF') for x in kept if x.startswith('E_') and x!='E_REF')
        contrasts[str(lag)] = {a+'-'+b:contribution(kept[a],kept[b]) for a,b in pairs}
    return dict(books=summary, max_delta=maximum, ref=match, contrasts=contrasts)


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
        result = audit(root)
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
    require(files == rows[1]['saved'] and audit(root) == rows[1]['result'], 'verification changed')
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify'))
    parser.add_argument('name')
    args = parser.parse_args()
    require(re.fullmatch(r'conditional05_[0-9]{2}', args.name) and TEMP.resolve() == TEMP, 'invalid wave')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP / 'numba')
    print((run if args.action == 'run' else verify)(TEMP/args.name))
