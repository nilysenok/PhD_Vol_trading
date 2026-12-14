from pathlib import Path
import importlib.util
import pandas as pd
import numpy as np
s=importlib.util.spec_from_file_location('jump315',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/jump_input315.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_missing_bounds_and_nonfinite_never_deleted():
 p=pd.DataFrame({'rv':[1.,1.,np.nan,1.,1.],'jump':[0.,-1.,np.nan,2.,np.inf]})
 result=a.checks(p,[1.]*5)
 assert result==dict(n=5,missing=1,rv_diff=1,negative=1,above=2,nonfinite=2)


def test_source_cut_rejects_forbidden_future_before_read():
 import pytest
 with pytest.raises(AssertionError):a.source('2026-02-04')
