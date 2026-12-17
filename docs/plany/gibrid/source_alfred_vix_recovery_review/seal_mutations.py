"""Simulate additions/removal in old ledger enumeration without touching old files."""
from pathlib import Path
from unittest.mock import patch
from ..source_alfred_vix_recovery import snapshot as S
from ..source_alfred_vix_dense import contract as C
from .pure import denied


def run():
    real=list(S.OLD.rglob('*'))
    class Extra:
        name='UNATTEMPTED.json'
        def is_file(self):return True
        def relative_to(self,root):return Path('work/intents/UNATTEMPTED.json')
    original=Path.rglob
    def enumerate_as(items):
        def replacement(path,pattern):
            return iter(items) if path==S.OLD else original(path,pattern)
        return replacement
    with patch.object(Path,'rglob',enumerate_as(real+[Extra()])):denied(lambda:S.load_plan())
    files=[p for p in real if p.is_file() and p.name!='.gitignore']
    with patch.object(Path,'rglob',enumerate_as([p for p in real if p!=files[0]])):denied(lambda:S.load_plan())
    assert C.HERE.name=='source_alfred_vix_dense'
    return dict(passed=True,old_addition_and_removal_denied=True,old_files_mutated=0)
