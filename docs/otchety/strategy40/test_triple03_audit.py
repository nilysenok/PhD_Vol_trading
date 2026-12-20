"""Synthetic cross-tabs. Do not double count a loss at the deleted intersection."""
from fractions import Fraction as Q
import pytest

from audit_triple03 import delete


def test_loss_on_intersection_and_win_elsewhere():
    d={(1,'a'):-60,(1,'b'):10,(2,'a'):15,(2,'b'):Q(5,2)}
    full,years,assets,left=delete(d,[1,2],['a','b'])
    assert full==Q(-65,2) and years[1]==-50 and assets['a']==-45
    assert left=={(1,'a'):Q(5,2),(1,'b'):15,(2,'a'):10,(2,'b'):-60}


def test_missing_is_not_zero():
    with pytest.raises(ValueError,match='complete grid'):
        delete({(1,'a'):0,(2,'b'):0},[1,2],['a','b'])


def test_same_year_not_carried_to_second_period():
    first={(1,'a'):0,(1,'b'):0,(2,'a'):0,(2,'b'):1}
    with pytest.raises(ValueError,match='complete grid'):
        delete(first,[2,3],['a','b'])
