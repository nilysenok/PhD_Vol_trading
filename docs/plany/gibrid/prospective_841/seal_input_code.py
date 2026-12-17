"""Freeze static local input dependencies only; never import a data reader."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
DOC = Path(__file__).resolve().parent
BASE = DOC.parent


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def dependencies(roots):
    pending, found = list(roots), set()
    def add_module(name):
        stem = REPO.joinpath(*name.split('.'))
        for path in (stem.with_suffix('.py'), stem/'__init__.py'):
            if path.is_file() and path not in found:
                pending.append(path)
    while pending:
        path = pending.pop().resolve()
        if path in found:
            continue
        if not path.is_relative_to(REPO) or not path.is_file():
            raise ValueError('841_INPUT_DEPENDENCY_MISSING:'+str(path))
        found.add(path)
        if path.suffix != '.py':
            continue
        relative = path.relative_to(REPO).with_suffix('')
        parts = list(relative.parts)
        package = parts[:-1]
        for depth in range(1, len(package)+1):
            initializer = REPO.joinpath(*package[:depth])/'__init__.py'
            if initializer.is_file() and initializer not in found:
                pending.append(initializer)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    add_module(alias.name)
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package)-node.level+1] if node.level else []
                module = prefix+(node.module.split('.') if node.module else [])
                if module:
                    add_module('.'.join(module))
                for alias in node.names:
                    if alias.name != '*':
                        add_module('.'.join(module+[alias.name]))
    return found


def seal():
    roots = [REPO/'models_v2/gl3v/gibrid'/name for name in
             ('options_input841.py', 'options_guard841.py', 'options_lineage841.py')]
    roots.append(Path(__file__).resolve())
    roots.extend(DOC/name for name in ('input_pure.py', 'input_flow_pure.py', 'kge_prefix_pure.py'))
    files = dependencies(roots)
    identity = json.loads((BASE/'source_s01_canonical_keys/BYTE_IDENTITY.json').read_text())
    files.update(REPO/relative for relative in identity['sealed_code_chain_sha256'])
    keys = json.loads((BASE/'source_s01_canonical_keys/KEYS_VERDICT.json').read_text())
    source_metadata = REPO/keys['source_metadata']
    if sha(source_metadata) != keys['source_metadata_sha256']:
        raise ValueError('841_SOURCE_METADATA_CHECKSUM_CHANGED')
    files.add(source_metadata)
    for folder in ('source_cboe_dated_close_api', 'source_cboe_dated_close_dev'):
        files.update((BASE/folder).glob('*.py'))
    files.update(DOC/name for name in ('INPUT_SCHEMA.md', 'INPUT_PLAN.md', 'INPUT_AUTHORITY_PLAN.md',
                                     'NUMERICAL_FREEZE.json', 'NATIVE_LINEAGE_IDENTITY.json',
                                     'NUMERICAL_REPRESENTATION.md'))
    numerical = json.loads((DOC/'NUMERICAL_FREEZE.json').read_text())
    files.update(REPO/relative for relative in numerical['files_sha256'])
    hashes = {}
    for path in sorted(files):
        relative = path.relative_to(REPO).as_posix()
        actual = path.read_bytes()
        expected = subprocess.check_output(['git', 'show', 'HEAD:'+relative], cwd=REPO)
        if actual != expected:
            raise ValueError('841_COMMIT_INPUT_DEPENDENCY_BEFORE_SEAL:'+relative)
        hashes[relative] = sha(path)
    return dict(scope='OPTIONS841_DEV_INPUT_ONLY', files=hashes,
        numerical_freeze_sha256=sha(DOC/'NUMERICAL_FREEZE.json'),
        lineage_identity_sha256=sha(DOC/'NATIVE_LINEAGE_IDENTITY.json'),
        data_decoded=0, head_fit=0, quality=0,
        dependency_policy='STATIC_IMPORT_CLOSURE_PLUS_EXPLICIT_SOURCE_RESOLVER_AND_API')


if __name__ == '__main__':
    if sys.argv[1:] != ['--seal-code']:
        raise SystemExit('code only: --seal-code')
    value = seal()
    with (DOC/'SOURCE_CODE_LOCK.json').open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write('\n')
    print('PASS frozen input dependencies; source/model/target readers imported0')
