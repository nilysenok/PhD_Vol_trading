"""Exercise both MARKET A / COUNTER B2 fixtures without writing signed journals."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('kind', ['cash', 'positive'])
def test_s6_market_aggregation(kind):
    script = """
import sys
from test_market import stress
events = []
stress(sys.argv[1], lambda name, **data: events.append((name, data)))
(event, result), = events
assert event == 'FIXTURE' and result['kind'] == sys.argv[1]
assert len(result['report']) == 11 and set(result['bytes']) == {'author', 'independent'}
"""
    folder = Path(__file__).resolve().parent/'S6/market'
    subprocess.run([sys.executable,'-B','-c',script,kind],cwd=folder,check=True,timeout=240)
