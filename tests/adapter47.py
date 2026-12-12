"""Explicit staging imports; canonical tests never default to leftover TMP."""
import importlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path
ROOT=Path(os.environ.get('TREND47_TEST_ROOT',Path(__file__).resolve().parents[1])).resolve()
SOURCE=Path(os.environ.get('TREND47_SOURCE',ROOT/'scripts/trend')).resolve()
OVERLAY=frozenset(('cel_grid47','cel_sel47','cel_select47','cel_run47','cel_doc47',
                  'cel_cmd47','cel_bd','cel_cmdlate','cel_sel25','cel_vorota','cel_wrt'))


class ExplicitSource(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if '.' in name:return None
        candidate=SOURCE/(name+'.py')
        if candidate.is_file():return importlib.util.spec_from_file_location(name,candidate)
        if name in OVERLAY or (name.startswith('cel_') and name.endswith('47')):raise ImportError('incomplete explicit47 source: '+str(candidate))
        return None


if os.environ.get('TREND47_SOURCE'):
    for name in OVERLAY:
        old=sys.modules.get(name)
        if old is not None and Path(old.__file__).resolve().parent!=SOURCE:
            raise RuntimeError('fresh isolated process required for47 source: '+name)
    sys.meta_path.insert(0,ExplicitSource())
sys.path.insert(0,str(SOURCE));sys.path.append(str(ROOT/'scripts/trend'));sys.path.append(str(ROOT/'tests'))


def module(name):
    m=importlib.import_module(name)
    if (name in OVERLAY or name.endswith('47')) and Path(m.__file__).resolve().parent!=SOURCE:
        raise AssertionError('unexpected47 module source: '+name)
    return m
