"""Import boundary only; root authorizes execution separately."""
import importlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
SOURCE = Path(os.environ.get('TREND44_SOURCE', ROOT / 'scripts/trend')).resolve()


class ExplicitOverlay(importlib.abc.MetaPathFinder):
    """Parent modules alter sys.path; explicit test overlay must still win."""
    def find_spec(self, fullname, path=None, target=None):
        if '.' in fullname:
            return None
        candidate=SOURCE/(fullname+'.py')
        if candidate.is_file():
            return importlib.util.spec_from_file_location(fullname,candidate)
        return None


if os.environ.get('TREND44_SOURCE'):
    sys.meta_path.insert(0,ExplicitOverlay())
sys.path.insert(0, str(SOURCE))
if os.environ.get('TREND44_BASE'):
    sys.path.insert(1, str(Path(os.environ['TREND44_BASE']).resolve()))
sys.path.append(str(ROOT / 'scripts/trend'))
sys.path.append(str(ROOT / 'tests'))


def module(name):
    out = importlib.import_module(name)
    if name.endswith('44') and Path(out.__file__).resolve().parent != SOURCE:
        raise AssertionError('source44 imported from unexpected directory')
    return out
