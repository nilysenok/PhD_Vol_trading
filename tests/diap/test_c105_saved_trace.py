"""Saved-only diagnostic domain mapping, never historical strategies."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c105_saved_trace as C


def states(j=np.nan,guard=False,potential=False,ready=True):
    return pd.DataFrame([dict(ticker='T',bar=17,J=j,guard=guard,potential=potential,ready=ready)])


def test_undefined_three_hour_diagnostic_guard_does_not_create_event():
    result=C.hourly_guard_domain(states(),states(guard=True))
    assert result['representation_differences']==1
    assert result['undefined_J_rows']==1


@pytest.mark.parametrize('j',[0.,.2,np.inf,-np.inf])
def test_meaningful_guard_mismatch_is_rejected(j):
    with pytest.raises(AssertionError):C.hourly_guard_domain(states(j=j),states(j=j,guard=True))


@pytest.mark.parametrize('left,right',[(np.nan,.2),(.2,np.nan)])
def test_one_sided_undefined_J_is_rejected_even_without_guard_change(left,right):
    with pytest.raises(AssertionError):C.hourly_guard_domain(states(j=left),states(j=right))


@pytest.mark.parametrize('left,right',[(True,True),(False,True),(True,False)])
def test_potential_true_or_mismatch_cannot_hide_guard_disagreement(left,right):
    with pytest.raises(AssertionError):C.hourly_guard_domain(states(potential=left),states(potential=right,guard=True))


def test_ready_difference_is_always_rejected():
    with pytest.raises(AssertionError):C.hourly_guard_domain(states(ready=False),states())


def test_mapped_diagnostics_do_not_waive_WFB_on_defined_domain():
    a=states(j=.2).assign(W=100.,B=99.,F='[99,100,101]')
    b=a.copy();b['W']=101.
    with pytest.raises(AssertionError):C.frame(a,b,['ticker','bar'],['J','W','B','F'])
    b=a.copy();b['F']='[99,100,102]'
    with pytest.raises(AssertionError):C.frame(a,b,['ticker','bar'],['J','W','B','F'])


def test_different_bar_identity_is_not_an_allowed_mapping():
    a=states();b=states();b['bar']=18
    with pytest.raises(AssertionError):C.hourly_guard_domain(a,b)
