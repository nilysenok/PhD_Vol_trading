"""Frozen V2/source guard only. No historical matrix or response readers."""
import json
from pathlib import Path
import subprocess
import sys
from .input837 import ROOT, REPO, frozen, sha
from .input838 import guard as previous_guard

MATH_COMMIT = 'a07d742a0'
FORMULAS = ('prospective_839/MATH_DRAFT.md', 'prospective_839/SUPPORT_CONTRACT_V2.md')
CODE_PATHS = ('models_v2/gl3v/gibrid/core839.py', 'models_v2/gl3v/gibrid/input839.py',
              'models_v2/gl3v/gibrid/ordinary839.py', 'models_v2/gl3v/gibrid/codec839.py',
              'models_v2/gl3v/gibrid/core838.py')


def guard(caller=None):
    previous = previous_guard()
    for relative in FORMULAS:
        path = ROOT / relative
        old = subprocess.check_output(['git', 'show', MATH_COMMIT+':'+str(path.relative_to(REPO))], cwd=REPO)
        assert path.read_bytes() == old, '839 V2 mathematical contract must remain immutable'
        frozen(path)
    frozen(ROOT / 'kartochki/K842_krug839.md')
    for relative in CODE_PATHS:
        frozen(REPO / relative)
    if caller is not None:
        frozen(Path(caller).resolve())
    for relative in ('early_838_inputs/manifest.json', 'early_838/manifest.json',
                     'review_838/input_validation.json', 'review_838/fit_validation.json'):
        frozen(ROOT / relative)
    fitted = json.loads((ROOT / 'review_838/fit_validation.json').read_text())
    assert fitted['passed'] and fitted['files'] == 54 and fitted['solvers'] == 144
    assert fitted['forecast_values'] == 308040 and fitted['personal'] == 918
    assert fitted['raw_S01_selected_targets'] and fitted['canonical_h_anchor']
    assert len(fitted['gates']) == 6 and all(item['passed'] for item in fitted['gates'])
    return dict(previous=previous, math_source_commit=MATH_COMMIT,
        card_sha256=sha(ROOT / 'kartochki/K842_krug839.md'),
        formula_sha256={relative: sha(ROOT / relative) for relative in FORMULAS},
        code_sha256={relative: sha(REPO / relative) for relative in CODE_PATHS},
        scope='DEV2016_2018_METADATA_ONLY_UNTIL_SEPARATE_CALLER_FREEZE')


if __name__ == '__main__':
    if '--preflight' not in sys.argv:
        raise SystemExit('guard only: --preflight; no real readers')
    guard()
    print('PASS: V2/card/code/source520/immutable C838 guard; fit and quality closed')
