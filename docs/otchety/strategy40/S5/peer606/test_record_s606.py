import json
from hashlib import sha256
import pytest

from peer606.record import receipt


def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def test_start_before_input(tmp_path):
    p = tmp_path / 'test.jsonl'
    pins = {'fake': sha256(b'sample').hexdigest()}
    def fake():
        a, = read(p)
        assert a['event'] == 'START' and a['calls'] == 0
        assert a['pins'] == pins and a['time'].endswith('+00:00')
        return {'match': 39}
    digest = receipt(p, pins, 'fictional', fake)
    a, b = read(p)
    assert b['event'] == 'SUCCESS' and b['calls'] == 0 and b['result'] == {'match':39}
    with pytest.raises(FileExistsError):
        receipt(p, pins, 'fictional', fake)
    assert digest == sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize('bad', [None, {}, {'a': float('nan')}, KeyboardInterrupt(), ValueError('bad')])
def test_failure_stops_and_keeps_prefix(tmp_path, bad):
    p = tmp_path / 'test.jsonl'
    pins = {'fake': 'a' * 64}
    def fake():
        if isinstance(bad, BaseException):
            raise bad
        return bad
    with pytest.raises((ValueError, KeyboardInterrupt)):
        receipt(p, pins, 'fictional', fake)
    start, stop = read(p)
    assert start['event'] == 'START' and stop['event'] == 'STOP'
    assert start['calls'] == stop['calls'] == 0
    before = p.read_bytes()
    with pytest.raises(FileExistsError):
        receipt(p, pins, 'fictional', lambda: {'ok': 1})
    assert p.read_bytes() == before


def test_bad_signature(tmp_path):
    p = tmp_path / 'test.jsonl'
    with pytest.raises(ValueError):
        receipt(p, {'fake': 'A' * 64}, 'fictional', lambda: pytest.fail('must not start'))
    assert not p.exists()
