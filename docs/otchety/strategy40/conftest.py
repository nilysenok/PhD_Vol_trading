"""Keep strategy-specific imports local when collecting the four suites together."""
from pathlib import Path
import os
import sys

import pytest

HERE = Path(__file__).resolve().parent
# Nested suites use their own strategy's fixtures and local packages.
for tree in ('S2','S5'):
    if str(HERE/tree) not in sys.path:
        sys.path.append(str(HERE/tree))

# This frozen CLI writes a numbered evidence file. test_market_fixtures.py calls its
# two checks directly, with ephemeral storage and no change to the numbered proof.
collect_ignore = ['S6/market/test_market.py']


def isolate_rules(folder, patch):
    patch.syspath_prepend(str(folder))
    for path in folder.glob('rules[0-9]*.py'):
        existing = sys.modules.get(path.stem)
        if existing is not None and Path(existing.__file__).resolve() != path:
            patch.delitem(sys.modules,path.stem)


def s3_paths(module, patch):
    """Keep the CLI's imports available to later tests without leaking them to S2."""
    project = HERE / 'S3'
    # S5 imports a namespace package named conditional. The diagnostics CLI
    # uses the same bare name for a single file. Scope its alias to that test.
    series = next((n for n in (7, 8) if project / f'series{n:02}' in module.parents), None)
    if series is not None or HERE / 'science' / 'sources' in module.parents:
        patch.syspath_prepend(str(HERE))
        from science.sources import conditional
        patch.setitem(sys.modules, 'conditional', conditional)
    if series is not None:
        for n in range(2, series + 1):
            patch.syspath_prepend(str(project / f'series{n:02}'))
        patch.syspath_prepend(str(HERE / 'science' / 'sources'))


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    # Top-level imports in a test bind their module before any fixture runs.
    # S2 series03 and S3 both import rules76, with different meanings.
    with pytest.MonkeyPatch.context() as patch:
        if isinstance(collector,pytest.Module):
            s3_paths(collector.path,patch)
            # Y2–Y4 reuse the synthetic tapes of rounds 116 and 126 at import time.
            if HERE/'S3'/'series03'/'payments' in collector.path.parents:
                patch.syspath_prepend(str(HERE/'S3'/'series02'))
            for name in ('S2','S3'):
                if HERE/name in collector.path.parents:
                    isolate_rules(HERE/name,patch)
        yield


def fixture_reader(reader, panel):
    """Prevent synthetic S3 tests from asking pandas to open the development panel."""
    def load(source, *args, **kwargs):
        if isinstance(source, (str,os.PathLike)):
            path = Path(source).resolve()
            if panel == path or panel in path.parents:
                raise AssertionError('S3 synthetic test attempted to read the development panel')
        return reader(source,*args,**kwargs)
    return load


@pytest.fixture
def guarded_reader_factory():
    """Expose the exact guard to its test without importing a conftest by name."""
    return fixture_reader


@pytest.fixture(autouse=True)
def archive_first_attempt(request, monkeypatch):
    """Recreate the registry of each signed first-attempt unit test.

    All later tests and all runners use the cumulative registry, including retries.
    No replacement of count(), manifest() or expected values.
    """
    tests = {
        # Commit df2a7b304, 515 previews
        ('test_s3_index7.py', 'test_controlled'): (
            324, '4cb92cdbc822d1339f9f4de90b9efd5cf9bf640dfd0f8eac0a86f84905b30f47'),
        # Commit 360db6e19, 689 previews including both attempts at 324
        ('test_s3_bank7.py', 'test_flows'): (
            327, '6b168c7bf2b29915aca21267298d94375bc040c6484c1730a96e2dc063344491'),
    }
    key = request.path.name, request.node.name
    if request.path.parent != HERE/'S3/series07' or key not in tests:
        return
    last, expected = tests[key]
    from hashlib import sha256
    target = request.getfixturevalue('tmp_path')
    source = request.path.parent
    registry = sha256()
    for n in range(310, last + 1):
        for attempt in (('01','02') if n == 324 and last > n else ('01',)):
            name = f'views{n}_{attempt}.json'
            data = (source/name).read_bytes()
            registry.update(sha256(data).digest())
            (target/name).write_bytes(data)
    assert registry.hexdigest() == expected
    gate = getattr(request.module, f'stage{last}').a
    monkeypatch.setattr(gate, 'HERE', target)


@pytest.fixture(autouse=True)
def local_rules(request, monkeypatch):
    if request.path.parent == HERE:
        # A separate S6 preflight suite also supplies a top-level check.py.
        monkeypatch.syspath_prepend(str(HERE))
        existing = sys.modules.get('check')
        if existing is not None and Path(existing.__file__).resolve() != HERE/'check.py':
            monkeypatch.delitem(sys.modules, 'check')
        return
    # Later series import helpers from the first series by their bare names.
    # Resolve the original strategy even for tests nested under seriesNN.
    folder = HERE / request.path.relative_to(HERE).parts[0]
    if folder == HERE/'S3':
        s3_paths(request.path,monkeypatch)
        import pandas as pd
        panel = HERE.parents[2]/'data/run/strategy40/s3-70'
        monkeypatch.setattr(pd,'read_parquet',fixture_reader(pd.read_parquet,panel))
        if folder/'series03' in request.path.parents:
            # The X1 replay imports rules1 and peer1 when the test runs. Collection
            # has already restored sys.path after importing the third series.
            monkeypatch.syspath_prepend(str(folder/'series02'/'corrections'))
    if folder in (HERE/'S2', HERE/'S3'):
        isolate_rules(folder,monkeypatch)
