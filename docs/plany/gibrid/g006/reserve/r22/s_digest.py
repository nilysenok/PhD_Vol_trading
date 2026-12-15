"""Compact deterministic witnesses; no source or outcomes are read here."""
import hashlib
import json
from pathlib import Path
import re
from real import real, Real


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def expression(expr, cache=None):
    cache = {} if cache is None else cache
    expr = real(expr)
    if expr in cache:
        return cache[expr]
    if expr.rational is not None:
        q = expr.rational
        encoded = ['q', str(q.numerator), str(q.denominator)]
    else:
        encoded = [expr.op]+[expression(x, cache) for x in expr.args]
    cache[expr] = digest(encoded)
    return cache[expr]


def expressions(values):
    cache = {}
    return digest([expression(x, cache) for x in values])


def certificate(report):
    return digest({k: v for k, v in report.items() if not k.startswith('_')})


def verify_code_lock(path):
    here = Path(__file__).resolve().parent
    path = Path(path).resolve()
    if path.parent != here and here not in path.parent.parents:
        raise PermissionError('code lock must be inside own r22')
    raw = path.read_bytes()
    lock = json.loads(raw)
    for location, entries in [(path.parent, lock['files']),
                              (here, lock.get('own_parent_dependencies', {}))]:
        for name, sha in entries.items():
            if re.fullmatch('[a-zA-Z0-9_]+[.]py', name) is None:
                raise ValueError('only code filenames in lock')
            candidate = location/name
            if candidate.is_symlink() or hashlib.sha256(candidate.read_bytes()).hexdigest() != sha:
                raise ValueError('changed code '+name)
    return hashlib.sha256(raw).hexdigest()
