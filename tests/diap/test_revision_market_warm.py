"""Warm-up probe with generated rows only, no archived inputs."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_market_check02_fixtures import books
from revision_market_check import derive as original
from revision_market_check02 import derive as independent
from revision_market_author import derive as author
from revision_market_verify import reconcile,compare


def test_before():
    with pytest.raises(ValueError,match='Source inventories differ'):
        original(books())


def test_after():
    l=author(books())
    r=independent(books())
    for tables in [l,r]:
        reconcile(tables,'A')
        assert tables['F'].signal.min()>='2015'
    for k in 'DTFHJLPR':
        assert compare(k,l[k],r[k])<=2e-12
