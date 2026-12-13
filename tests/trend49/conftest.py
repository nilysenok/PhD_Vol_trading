"""Module-isolated actual producer imports; old fullbranch modules remain intact."""
import sys
import pytest
from .adapter49 import load,deactivate_guards

@pytest.fixture(scope='module')
def api(tmp_path_factory):
    previous={n:m for n,m in sys.modules.items() if n.startswith('cel_')}
    search=list(sys.path)
    for n in previous:sys.modules.pop(n)
    try:
        modules,postcheck=load(tmp_path_factory.mktemp('source49')/'code')
        yield modules
        postcheck()
    finally:
        for n in list(sys.modules):
            if n.startswith('cel_'):sys.modules.pop(n)
        sys.modules.update(previous);sys.path[:]=search
        deactivate_guards()
