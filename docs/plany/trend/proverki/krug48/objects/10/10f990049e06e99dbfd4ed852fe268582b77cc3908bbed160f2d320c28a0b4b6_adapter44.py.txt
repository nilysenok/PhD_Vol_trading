"""Import boundary only; root authorizes execution separately."""
import importlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('TREND44_TEST_ROOT', Path(__file__).resolve().parents[1])).resolve()
if not (ROOT / 'scripts/trend/cel.py').is_file():
    raise RuntimeError('TMP tests require explicit TREND44_TEST_ROOT; canonical default is the test repository')
overrides = [Path(os.environ[k]).resolve() for k in ('TREND44_SOURCE','UNIT44_SOURCE') if os.environ.get(k)]
if len(set(overrides)) > 1:
    raise RuntimeError('TREND44_SOURCE and UNIT44_SOURCE must name the same explicit source')
SOURCE = overrides[0] if overrides else ROOT / 'scripts/trend'
OVERLAY_MODULES = frozenset(('cel_grid44','cel_sel44','cel_select44','cel_run44',
    'cel_doc44','cel_cmd44','cel_unit44','cel_sel25','cel_cmdlate','cel_bd',
    'cel_vorota','cel_wrt'))


class ExplicitOverlay(importlib.abc.MetaPathFinder):
    """Parent modules alter sys.path; explicit test overlay must still win."""
    def find_spec(self, fullname, path=None, target=None):
        if '.' in fullname:
            return None
        candidate=SOURCE/(fullname+'.py')
        if candidate.is_file():
            return importlib.util.spec_from_file_location(fullname,candidate)
        if fullname in OVERLAY_MODULES:
            raise ImportError('Explicit44 source is incomplete: '+str(candidate))
        return None


if overrides:
    for name in OVERLAY_MODULES:
        loaded=sys.modules.get(name)
        if loaded is not None and Path(loaded.__file__).resolve().parent != SOURCE:
            raise RuntimeError('Use a fresh isolated process for explicit44 source: '+name)
    sys.meta_path.insert(0,ExplicitOverlay())
sys.path.insert(0, str(SOURCE))
sys.path.append(str(ROOT / 'scripts/trend'))
sys.path.append(str(ROOT / 'tests'))


def module(name):
    out = importlib.import_module(name)
    if (name.endswith('44') or name in OVERLAY_MODULES) and Path(out.__file__).resolve().parent != SOURCE:
        raise AssertionError('source44 imported from unexpected directory')
    return out
