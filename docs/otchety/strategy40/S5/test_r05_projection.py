from copy import deepcopy
import json
import os

import pandas as pd
import pytest

from r05_adapter import START, LIMIT, PAPERS, bind, compare_input_proofs
from r05_input_check import prepare, original
from r05_projection import (NOMINAL, locked, nominal118, aux1734, project,
                            prices, pq)
from r05_replay import TEMP


@pytest.fixture(scope='module')
def generated():
    from tempfile import TemporaryDirectory
    bind()
    TEMP.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TEMP) as folder:
        from pathlib import Path
        base = Path(folder)
        spec, expected = prepare(base, 'author')
        yield base, spec, expected


def test_where_pushdown(generated, monkeypatch):
    folder, _, _ = generated
    read, calls = pq.read_table, []

    def spy(stream, **kwargs):
        calls.append(kwargs)
        return read(stream, **kwargs)

    monkeypatch.setattr(pq, 'read_table', spy)
    actual = prices(folder / 'M10')
    assert len(calls) == len(PAPERS)
    for call in calls:
        assert call == dict(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'],
                            filters=[('timestamp', '>=', START), ('timestamp', '<', LIMIT)])
    pd.testing.assert_frame_equal(actual, original('positive').original_raw, check_exact=True)


def test_locked(generated):
    base, _, _ = generated
    path = base / 'target'
    path.write_bytes(b'a')
    with pytest.raises(ValueError, match='changed'):
        with locked(base, 'target'):
            path.write_bytes(b'changed-size')
    for rel in ('../target', '/target', 'foo//x', './target'):
        with pytest.raises(ValueError):
            with locked(base, rel):
                pytest.fail('unsafe path')
    (base / 'linked').symlink_to(path)
    with pytest.raises(OSError):
        with locked(base, 'linked'):
            pytest.fail('accepted symlink')
    os.link(path, base / 'linked2')
    with pytest.raises(ValueError, match='linked'):
        with locked(base, 'target'):
            pytest.fail('accepted hardlink')


def test_digest_roles_and_missing_step(generated):
    base, spec, expected = generated
    for role, pair in [('independent', spec['pins118']),
                       ('author', ('0'*64, spec['pins118'][1])),
                       ('author', (spec['pins118'][0], '0'*64))]:
        with pytest.raises(ValueError, match='identity|SHA'):
            nominal118(base / 'C118', role, pair)
    with pytest.raises(ValueError, match='SHA'):
        aux1734(base / 'R1734', dict(spec['pins1734'], manifest='f'*64))
    rate, _ = nominal118(base / 'C118', 'author', spec['pins118'])
    reduced = rate.drop(pd.Timestamp('2016-01-01'))
    assert rate.reindex(pd.date_range(START, LIMIT), method='ffill').equals(
        reduced.reindex(pd.date_range(START, LIMIT), method='ffill'))
    from c102_provenance import digest as signature
    changed = deepcopy(expected)
    changed['selected_sources'][NOMINAL] = signature(reduced)
    with pytest.raises(ValueError, match='selected_sources'):
        compare_input_proofs(changed, expected)


def test_json_metadata():
    with pytest.raises(ValueError, match='duplicate'):
        project(b'{"x":1,"x":2}', [('x',)])
    with pytest.raises(ValueError, match='missing'):
        project(b'{"metrics":{"rate":2}}', [('inputs', 'rate')])
    sample = dict(metrics=dict(rate=10, ignore=['abc}', '["', [3]]), inputs=dict(rate=1.))
    assert project(json.dumps(sample).encode(), [('inputs', 'rate')]) == {'rate': 1.}
