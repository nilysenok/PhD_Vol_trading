"""Keep strategy-specific imports local when collecting the four suites together."""
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
# S5 also has nested suites importing the sibling 'conditional' package.
if str(HERE/'S5') not in sys.path:
    sys.path.append(str(HERE/'S5'))

# This frozen CLI writes a numbered evidence file. test_market_fixtures.py calls its
# two checks directly, with ephemeral storage and no change to the numbered proof.
collect_ignore = ['S6/market/test_market.py']


@pytest.fixture(autouse=True)
def local_rules(request, monkeypatch):
    folder = request.path.parent
    if folder in (HERE/'S2', HERE/'S3'):
        # Both trees use bare imports such as "rules72", also during test runs.
        monkeypatch.syspath_prepend(str(folder))
        for path in folder.glob('rules[0-9]*.py'):
            name = path.stem
            existing = sys.modules.get(name)
            if existing is not None and Path(existing.__file__).resolve() != path:
                monkeypatch.delitem(sys.modules, name)
