import importlib.util
from pathlib import Path
import pytest


def module():
    spec=importlib.util.spec_from_file_location('triple_s503',Path(__file__).with_name('triple.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strict_front_and_clones():
    audit=module()
    rows=[dict(id='x',a=1.,b=0.),dict(id='y',a=1.-2**-53,b=1.),
          dict(id='z',a=1.,b=0.),dict(id='w',a=1.-2**-53,b=0.)]
    f=audit.frontier(rows,('a','b'))
    assert f==dict(rows=4,different=3,front=[['x','z'],['y']])
    assert not audit.frontier([],('a','b'))['front']


def test_unknown_round_or_pin():
    audit=module()
    for n in (0,1,2,4):
        with pytest.raises(AssertionError):
            audit.release(n,'0'*64)
