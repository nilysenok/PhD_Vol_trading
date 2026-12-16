"""R1 exact formula/card/source freeze guard. No panel or model readers."""
import json
from pathlib import Path
import subprocess
import sys
from .input837 import ROOT, REPO, guard as source_guard, frozen, sha

DESIGN_COMMIT = 'f9955b590'
FORMULAS = ('prospective_838/R1_DESIGN.md', 'prospective_838/R1_REVIEW.md')
CODE_PATHS = ('models_v2/gl3v/gibrid/core838.py', 'models_v2/gl3v/gibrid/input838.py')


def guard(caller=None):
    # This first gate reads only committed source metadata and previous dev locks.
    admission = source_guard()
    for relative in FORMULAS:
        path = ROOT / relative
        old = subprocess.check_output(['git', 'show', DESIGN_COMMIT+':'+str(path.relative_to(REPO))], cwd=REPO)
        assert path.read_bytes() == old, 'R1 formulas must remain the pre-837-outcome version'
        frozen(path)
    frozen(ROOT / 'kartochki/K841_krug838.md')
    for relative in CODE_PATHS:
        frozen(REPO / relative)
    if caller is not None:
        frozen(Path(caller).resolve())
    frozen(ROOT / 'early_835/manifest.json')
    frozen(ROOT / 'early_837/manifest.json')
    frozen(ROOT / 'review_837/validation.json')
    previous = json.loads((ROOT / 'review_837/validation.json').read_text())
    assert previous['passed'] and previous['files'] == 54
    assert previous['source_horizon_passed'] and previous['raw_S01_target_passed']
    assert admission['source_model_admission'] is True and admission['predictor_admission'] is False
    return dict(source_admission=admission,
        card_sha256=sha(ROOT / 'kartochki/K841_krug838.md'),
        formula_source_commit=DESIGN_COMMIT,
        formula_sha256={relative: sha(ROOT / relative) for relative in FORMULAS},
        code_sha256={relative: sha(REPO / relative) for relative in CODE_PATHS})


if __name__ == '__main__':
    if '--preflight' not in sys.argv:
        raise SystemExit('guard only: --preflight; no real readers')
    guard()
    print('PASS: immutable pre-outcome R1/card/core and exact520 dev source; quality still closed')
