"""HEAD dependency delta over the immutable input lock; no reader imports."""
import json
from pathlib import Path
import sys
from .seal_input_code import dependencies, REPO, DOC, sha


def frozen(path):
    import subprocess
    relative = path.relative_to(REPO).as_posix()
    old = subprocess.check_output(['git', 'show', 'HEAD:'+relative], cwd=REPO)
    if path.read_bytes() != old:
        raise ValueError('841_COMMIT_HEAD_DEPENDENCY_BEFORE_SEAL:'+relative)


def seal():
    base_path = DOC/'SOURCE_CODE_LOCK.json'
    frozen(base_path)
    base = json.loads(base_path.read_text())
    for relative, expected in base['files'].items():
        path = REPO/relative
        frozen(path)
        if sha(path) != expected:
            raise ValueError('841_BASE_INPUT_CHANGED:'+relative)
    roots = [REPO/'models_v2/gl3v/gibrid'/name for name in
        ('options_fit_call841.py', 'options_head_guard841.py', 'options_head_synthetic841.py')]
    roots += [DOC/name for name in ('head_caller_pure.py', 'head_entry_pure.py',
                                    'head_run_mock.py', 'head_loader_pure.py')]
    roots.append(Path(__file__).resolve())
    files = dependencies(roots)
    files.update((DOC/'HEAD_CALLER_PLAN.md', REPO/'models_v2/gl3v/gibrid/options_head_primary841.json'))
    delta = {}
    for path in sorted(files):
        relative = path.relative_to(REPO).as_posix()
        frozen(path)
        if relative not in base['files']:
            delta[relative] = sha(path)
    return dict(scope='OPTIONS841_HEAD_CALLER_ONLY',
        base_input_code_lock_sha256=sha(base_path), files=delta,
        numerical_representation_sha256=sha(DOC/'NUMERICAL_REPRESENTATION.md'),
        source_data_read=0, selected_Y_read=0, head_fit=0, quality=0)


if __name__ == '__main__':
    if sys.argv[1:] != ['--seal-code']:
        raise SystemExit('code only: --seal-code')
    value = seal()
    with (DOC/'HEAD_CALLER_CODE_LOCK.json').open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write('\n')
    print('PASS HEAD dependency delta; source/response readers imported0')
