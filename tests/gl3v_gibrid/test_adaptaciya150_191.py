import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('adapt_audit',Path('docs/plany/gibrid/proverka/adaptaciya150_191.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_display_rounding_uses_last_displayed_decimal_including_exponents():
    a.rounded('0,286390',.28639049)
    a.rounded('−0,005610',-.00561049)
    a.rounded('1,395e−16',1.3948728756053193e-16)


def test_reject_difference_larger_than_display_rounding():
    with pytest.raises(AssertionError):a.rounded('0,286390',.28639051)
    with pytest.raises(AssertionError):a.rounded('1,395e−16',1.396e-16)
