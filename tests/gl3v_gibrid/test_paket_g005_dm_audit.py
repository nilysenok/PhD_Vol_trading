"""Semantic checks for package attribution and equal-paper aggregation."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('pkg_audit',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/paket_g005_dm_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_multiplier_changes_level_weights_not_dividend():
    k=np.array([.001,.002]);l=np.array([.003,.005]);m=np.array([2.,.5]);d=np.array([.0001,.0003])
    wk,wl,ck,cl,div=a.attribution(k,l,m,d)
    np.testing.assert_array_equal(wk+wl,m)
    np.testing.assert_allclose(ck+cl+div,m*(.25*k+.75*l)+d)
    assert not np.allclose(ck+cl+div,m*(.25*k+.75*l+d))
    with pytest.raises(AssertionError):a.close(wk+wl,np.ones(2))


def test_metrics_equal_papers_even_for_unequal_row_counts():
    p=pd.DataFrame({'ticker':['A','A','A','B'],'rv':[1.,1.,1.,1.]})
    own=a.h37.metrics(p,np.ones(4),np.array([0.,0.,0.,4.]))
    assert own[0]==2. and own[0]!=1.
    assert own[1:]==[0.,0.,4]


def test_holm_family_is_not_nine_rules():
    p=np.array([.001,.02,.03,.04,.05,.06,.07,.08,.09])
    correct=a.h37.prev.a.old.holm(p)
    assert correct[0]==pytest.approx(.009)
    assert correct[0]!=pytest.approx(a.h37.prev.a.old.holm(p[:3])[0])
