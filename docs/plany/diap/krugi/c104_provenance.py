"""Deterministic selected-only provenance; no loader runs at import."""
import ast
import csv
import hashlib
import io
import json
import sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def selected_digest(value):
    from c102_provenance import digest
    return digest(value)


def target_snapshot(path):
    path = Path(path)
    raw = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    values = {}
    for row in rows:
        strategy, key = row['strategiya'], row['pokazatel']
        if key in values.setdefault(strategy, {}):
            raise ValueError('Duplicate target key')
        number = float(row['znachenie'])
        if not np.isfinite(number):
            raise ValueError('Nonfinite target value')
        values[strategy][key] = number
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                bytes_hex=raw.hex(), rows=rows, values=values)


def import_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(x.name for x in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Call) and node.args:
            function = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
            arg = node.args[0]
            if function in ('_mod', 'import_module', '__import__'):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names.add(arg.value)
    return sorted(names)


def source_closure(seeds, folders=None):
    folders = [BASE, ROOT/'scripts/diap'] if folders is None else list(map(Path, folders))
    pending, visited = sorted(map(Path, seeds)), set()
    while pending:
        path = pending.pop(0).resolve()
        if path in visited:
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        visited.add(path)
        if path.suffix != '.py':
            continue
        for name in import_names(ast.parse(path.read_text())):
            for folder in folders:
                candidate = folder/(name.split('.')[0]+'.py')
                if candidate.is_file() and candidate.resolve() not in visited:
                    pending.append(candidate)
    return tuple(sorted(visited))


def provenance(full, standard, original_standard, sources, operations,
               target_path=None, seeds=None):
    target_path = ROOT/'docs/plany/diap/celi_chestnyj.csv' if target_path is None else Path(target_path)
    if seeds is None:
        seeds = [BASE/'c104_reproduce.py', BASE/'c104_spec.py']
    code = source_closure(seeds)
    facts = [ROOT/'docs/plany/diap/kartochki/C104.md', BASE/'c103_unit_actions.json']
    market = lambda item: {k: v for k, v in item.items() if k != 'klyuch'}
    return dict(selected_sources={k: selected_digest(v) for k, v in sorted(sources.items())},
        full_market=selected_digest(market(full)), standard_market=selected_digest(market(standard)),
        original_standard_market=selected_digest(market(original_standard)),
        control_descriptors=operations, target_csv=target_snapshot(target_path),
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in code},
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in facts},
        pandas_version=pd.__version__, numpy_version=np.__version__,
        python_version=sys.version, numba_version=version('numba'), pyarrow_version=version('pyarrow'),
        serialization='selected schema/index/order/values; no raw source-file digest',
        legacy_event_policy='unavailable_public_E_API; transitions are executions only')


def provenance_digest(value):
    encoded = json.dumps(value, sort_keys=True, default=str, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()
