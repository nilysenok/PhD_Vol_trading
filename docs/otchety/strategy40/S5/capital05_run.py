"""Small, generated-only linear 17-book comparison. Separate immutable receipts for two roles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal

from capital05_panel import panel, matrix_signals, individual_signals
from capital05_money import BOOKS, evaluate, reference
from capital05_audit import compare
from r05_adapter import HERE, PROJECT, SOURCE, FINANCE, assemble, fingerprints, require
from r05_check import pins1734
from r05_replay import BUDGET, ROLES, TEMP, bindings, emit, persist, receipts, sha

PLAN = ('REF118', 'E_REF', *BOOKS[:-1])


def freeze():
    refs = bindings()
    from c104_provenance import source_closure
    paths = [HERE/name for name in ('CARD01.md', 'CAPITAL_REVIEW.md', 'CAPITAL_PEER.md',
                                    'CAPITAL_PROTOCOL.md', 'test_capital05.py')]
    paths += [Path(__file__).resolve(), HERE.parent/'R_1734_01.jsonl']
    for path in source_closure(paths, [HERE, SOURCE, FINANCE]):
        refs['files'][str(path.relative_to(PROJECT.parent))] = sha(path)
    refs['pins1734'] = pins1734()
    return refs


def write(folder, tables, scores, book, role):
    from c104_artifacts import durable_json
    folder.mkdir()
    records = {k: persist(folder, k, v) for k,v in sorted(tables.items())}
    durable_json(folder/'manifest.json', dict(role=role, book=book, scores=scores, artifacts=records))
    return sha(folder/'manifest.json')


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
                if book == 'E_REF':
                    decisions = (matrix_signals if role == 'author' else individual_signals)(market)
                tables, scores = evaluate(role, market, book, decisions, ref)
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


def receipt(root):
    require(root.resolve() == root and {p.name for p in root.iterdir()} == {*ROLES, 'wave.jsonl'}
            and all(not p.is_symlink() and (p.is_dir() or p.is_file() and p.stat().st_nlink == 1)
                    for p in root.rglob('*')), 'tree')
    files = receipts(root)
    encoded = json.dumps(files, sort_keys=True).encode()
    return dict(count=len(files), sha256=hashlib.sha256(encoded).hexdigest(),
                bytes={r:sum((root/name).stat().st_size for name in files if name.startswith(r+'/'))
                       for r in ROLES})


def audit(root):
    roles = [restore(root, r) for r in ROLES]
    require(next(roles[0]) == next(roles[1]), 'role inputs')
    return compare(PLAN, *roles)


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
    require(re.fullmatch(r'capital05_[0-9]{2}', args.name) and TEMP.resolve() == TEMP, 'invalid wave')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP / 'numba')
    print((run if args.action == 'run' else verify)(TEMP/args.name))
