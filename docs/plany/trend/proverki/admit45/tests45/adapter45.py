"""Explicit staging imports; canonical tests never default to leftover TMP."""
import importlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path
ROOT=Path(os.environ.get('TREND45_TEST_ROOT',Path(__file__).resolve().parents[1])).resolve()
SOURCE=Path(os.environ.get('TREND45_SOURCE',ROOT/'scripts/trend')).resolve()
OVERLAY=frozenset(('cel_grid45','cel_sel45','cel_select45','cel_run45','cel_doc45',
                  'cel_cmd45','cel_bd','cel_cmdlate','cel_sel25','cel_vorota','cel_wrt'))


class ExplicitSource(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if '.' in name:return None
        candidate=SOURCE/(name+'.py')
        if candidate.is_file():return importlib.util.spec_from_file_location(name,candidate)
        if name in OVERLAY or name.endswith('45'):raise ImportError('incomplete explicit45 source: '+str(candidate))
        return None


if os.environ.get('TREND45_SOURCE'):
    for name in OVERLAY:
        old=sys.modules.get(name)
        if old is not None and Path(old.__file__).resolve().parent!=SOURCE:
            raise RuntimeError('fresh isolated process required for45 source: '+name)
    sys.meta_path.insert(0,ExplicitSource())
sys.path.insert(0,str(SOURCE));sys.path.append(str(ROOT/'scripts/trend'));sys.path.append(str(ROOT/'tests'))


def module(name):
    m=importlib.import_module(name)
    if (name in OVERLAY or name.endswith('45')) and Path(m.__file__).resolve().parent!=SOURCE:
        raise AssertionError('unexpected45 module source: '+name)
    return m
