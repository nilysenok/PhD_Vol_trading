"""Frozen fixed HAR-J/LightGBM inputs, including h22 without k1."""
from pathlib import Path
import importlib.util
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug37 as author
spec=importlib.util.spec_from_file_location('audit37',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug37.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


@pytest.mark.parametrize('period',['full','T2019'])
@pytest.mark.parametrize('h',[1,5,22])
def test_frozen_inputs_match_independently_hashed_sources(period,h):
    p=author.inputs(period,h);expected=audit.inputs(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv','A','B','f_harj']],expected[['ticker','date','tp','rv','A','B','f_harj']])
    if period=='T2019':
        assert p.rol.eq('test2019').all()
        assert p.step.eq(2019).all()
