"""Lifecycle and crash recovery on private generated outputs only."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from wave05_store import (Role, Budget, NAME, REF, TEMP, checked_bytes, parse_entry, packed,
                          registry, directory)


@pytest.fixture()
def role():
    TEMP.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)/'author'
        root.mkdir()
        unit = Role(root,'cash','author',dict(generated=True))
        unit.inputs(dict(role='author',run_id=unit.uid))
        yield unit


def test_wrong_sequence(role):
    with pytest.raises(ValueError,match='wrong order'):
        role.attempt(REF,None,None,None)
    assert not role.starts
    with pytest.raises(ValueError,match='incomplete'):
        role.finish()
    with pytest.raises(ValueError,match='already started'):
        role.inputs({})
    with pytest.raises(ValueError,match='New empty'):
        Role(role.b.root,'cash','author',{})


def test_durable_start_and_abort(role):
    def interrupted():
        s, = role.starts
        assert parse_entry(checked_bytes(role.boot))['status']=='START'
        assert checked_bytes(role.root/directory(s)/'START.json')==packed(s)
        assert checked_bytes(role.registry)==registry(role.starts,role.mode)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt) as stop:
        role.attempt(NAME,interrupted,None,lambda:None)
    role.aborted(stop.value)
    events = [parse_entry(row) for row in checked_bytes(role.logpath).splitlines()]
    assert [r['status'] for r in events]==['RUN_START','START','INTERRUPTED','RUN_INTERRUPTED']
    assert events[-1]['not_run']==[REF]
    assert Budget.recover(role.b.root) is None
    with pytest.raises(ValueError):
        role.aborted(stop.value)


def test_go_withdrawn_before_callback(role):
    def gate():
        if role.starts:
            raise PermissionError('revoked')
    with pytest.raises(PermissionError) as err:
        role.attempt(NAME,lambda:pytest.fail('revoked grant'),None,gate)
    role.aborted(err.value)
    assert len(role.starts)==1 and b'ERROR' in role.logpath.read_bytes()


@pytest.mark.parametrize('where', ['csv','payload','budget'])
def test_torn_write(role, where):
    broken = []
    def io(fd,data):
        if not broken and ((where=='csv' and data.startswith(b'n,opisanie')) or
                           (where=='payload' and data==b'data')):
            broken.append(True)
            return os.write(fd,data[:1])
        return os.write(fd,data)
    def save():
        if where=='budget':
            role.b.plan(role.b.limit)
        else:
            role.b.write(role.root/'fragment.bin',b'data')
    role.b.write_fd = io
    with pytest.raises(OSError) as exc:
        role.attempt(NAME,save,None,lambda:None)
    role.aborted(exc.value)
    slot = Budget.recover(role.b.root)
    assert slot['status']=='ERROR' and slot['attempt_id']==role.starts[0]['attempt_id']
    assert slot['run_id']==role.uid and slot['role']=='author'
    with pytest.raises(ValueError):
        role.b.emergency(slot)
    with role.logpath.open('ab') as stream:
        stream.write(b'x')
    with pytest.raises(ValueError, match='prefix'):
        Budget.recover(role.b.root)


@pytest.mark.parametrize('name',['sources.json','provenance.json','lifecycle.jsonl'])
def test_mutated_source(role,name):
    with (role.root/name).open('ab') as f:
        f.write(b' ')
    with pytest.raises(ValueError,match='drift|proof|journal'):
        role.attempt(NAME,lambda:pytest.fail('changed proof'),None,lambda:None)
    assert not role.starts


def test_corrupt_boot(role):
    with role.boot.open('ab') as f:
        f.write(b' ')
    with pytest.raises(ValueError,match='journal'):
        role.guard()


def test_secured_paths(role):
    with pytest.raises(ValueError):
        role.b.write(role.root/'../oops',b'x')
    with pytest.raises(ValueError):
        role.b.write(role.boot,b'x')
