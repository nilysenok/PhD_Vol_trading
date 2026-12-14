"""Generated git blobs only. No project data or history."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'docs/plany/diap/krugi'))
import revision_early_author02 as a

SECRET = 'NO_COPY,"\nNO_COPY'
HASH = 'a0' * 8
B = ['1', '03', 'S5', HASH, '-0', '1.00', '1e-8', '+2', '0', '5E+1', '00', 'да', SECRET, 'validaciya', SECRET]


def crows():
    ids = [('R5-00', 'S6')] + [(f'R5-0{i}', 'S6') for i, _ in enumerate(range(6), 1)]
    ids += [(f'R5-{9 + i}', s) for i, s in enumerate(('S5', 'S6'))]
    return [[variant, strategy, SECRET, HASH, '1.23', '0', '1e-7',
             '2' if i else '0', '1.000 / 0.000 / -0.010 / 4.500', '+0.50' if i else '', SECRET]
            for i, (variant, strategy) in enumerate(ids)]


def raw(*rows):
    f = io.StringIO(newline='')
    csv.writer(f).writerows(rows)
    return f.getvalue().encode()


def setup_fake(tmp_path, monkeypatch, bad=None):
    root = tmp_path.resolve()
    (root / a.DEST.parent).mkdir(parents=True)
    (root / a.CARD.parent).mkdir(parents=True)
    (root / a.CARD).write_bytes(b'fake')
    monkeypatch.setattr(a, 'CARD_SHA', a.sha(b'fake'))
    (root / a.CARD02).write_bytes(b'update')
    monkeypatch.setattr(a, 'CARD02_SHA', a.sha(b'update'))
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    def git(*args, data=b''):
        return subprocess.run(['git', *args], cwd=root, env=env, input=data, capture_output=True, check=True).stdout.strip().decode()
    git('init', '-q')
    blobs = {}
    content = {'B': bad if bad is not None else raw(a.B, B, [], ['6','3','S6',*B[3:10],'1','нет',*B[12:]]),
               'C': raw(a.C, *crows())}
    for section, payload in content.items():
        blobs[section] = git('hash-object', '-w', '--stdin', data=payload)
    replacement = git('hash-object', '-w', '--stdin', data=SECRET.encode())
    git('replace', blobs['C'], replacement)
    monkeypatch.setattr(a, 'BLOBS', blobs)
    return root, content


def events(root):
    return [json.loads(x) for x in (root / a.DEST / 'journal.jsonl').read_text().splitlines()]


def test_roundtrip(tmp_path, monkeypatch, capsys):
    root, content = setup_fake(tmp_path, monkeypatch)
    read = a.blob
    calls = []
    def checked(folder, oid):
        assert events(root)[0]['status'] == 'START'
        calls.append(oid)
        return read(folder, oid)
    monkeypatch.setattr(a, 'blob', checked)
    assert a.execute(root)
    assert calls == list(a.BLOBS.values())
    start, end = events(root)
    assert start['sections'] == ['B', 'C']
    assert end['status'] == 'SUCCESS' and end['card'] == a.CARD_SHA
    assert end['card02'] == a.CARD02_SHA
    assert end['inputs'] == {key: a.sha(value) for key, value in content.items()}
    assert end['code'] == a.sha(Path(a.__file__).read_bytes())
    payload = (root / a.DEST / 'early.json').read_bytes()
    assert a.sha(payload) == end['sha256']
    obj = json.loads(payload)
    assert set(obj) == {'B', 'C'}
    assert obj['B']['2'] == dict(zip(a.B[:12], B[:12]))
    assert set(obj['B']) == {'2', '4'}
    assert obj['B']['4']['vhodov_vsego'] == '1'
    assert len(obj['C']) == 9
    assert obj['C']['2'][a.C[9]] is None
    assert obj['C']['3'][a.C[9]] == '+0.50'
    assert obj['C']['9']['strategiya'] == 'S5'
    assert obj['C']['2'][a.C[8]] == ['1.000', '0.000', '-0.010', '4.500']
    assert set(obj['C']['2']) == set(a.C) - {'opisanie', 'luchshaya_bumaga'}
    assert 'NO_COPY' not in str([obj, start, end, capsys.readouterr()])
    with pytest.raises(FileExistsError):
        a.execute(root)
    assert events(root) == [start, end]


@pytest.mark.parametrize('bad', [b'\xff', raw(a.B, [SECRET]), raw(['wrong'], B),
                                 raw(a.B, B) + b'"invalid', raw(a.B, B, B)])
def test_fail_private(tmp_path, monkeypatch, bad, capsys):
    root, _ = setup_fake(tmp_path, monkeypatch, bad)
    assert not a.execute(root)
    start, end = events(root)
    assert start['status'] == 'START' and end['status'] == 'ERROR' and end['section'] == 'B'
    assert 'NO_COPY' not in str([start, end, capsys.readouterr()])
    assert not (root / a.DEST / 'early.json').exists()


@pytest.mark.parametrize('problem', ['git', 'sha', 'card', 'card02', 'start', 'terminal'])
def test_backend(tmp_path, monkeypatch, problem):
    root, _ = setup_fake(tmp_path, monkeypatch)
    if problem == 'git':
        monkeypatch.setitem(a.BLOBS, 'B', '1'*40)
    elif problem == 'sha':
        monkeypatch.setattr(a.subprocess, 'run', lambda *args, **kw: subprocess.CompletedProcess(args, 0, b'wrong'))
    elif problem == 'card02':
        (root / a.CARD02).write_bytes(b'bad')
    elif problem == 'card':
        (root / a.CARD).write_bytes(b'other')
    else:
        original = a.log
        def fail(stream, status, **fields):
            if status == ('START' if problem == 'start' else 'SUCCESS'):
                raise OSError(SECRET)
            original(stream, status, **fields)
        monkeypatch.setattr(a, 'log', fail)
    if problem == 'start':
        monkeypatch.setattr(a, 'blob', lambda *args: pytest.fail('unexpected read'))
        with pytest.raises(OSError):
            a.execute(root)
        assert not events(root)
        return
    assert not a.execute(root)
    assert [r['status'] for r in events(root)] == ['START', 'ERROR']
    assert events(root)[1]['reason'] == dict(sha='blob_sha', git='git', card='card', card02='card02', terminal='read_or_write')[problem]
    assert 'NO_COPY' not in str(events(root))


def test_filter_and_identity():
    hidden = [SECRET]*15
    hidden[13] = 'validaciya'
    assert a.variants(raw(a.B, hidden, ['01', SECRET, 'S5', *hidden[3:]])) == {}
    hidden[13] = 'test'
    with pytest.raises(a.Invalid, match='mode'):
        a.variants(raw(a.B, hidden))
    with pytest.raises(a.Invalid, match='duplicate'):
        a.variants(raw(a.B, B, ['1', '3', *B[2:]]))


@pytest.mark.parametrize('i,value', [(1,'-1'),(1,'٣'),(3,'Z'*16),(4,''),(5,'+inf'),(6,' NaN'),
                                     (7,'1.'),(8,'.2'),(9,'0 '),(10,'2.0'),(11,'нет'),(13,'test')])
def test_bad_b(i,value):
    row = B.copy()
    row[i] = value
    with pytest.raises(a.Invalid):
        a.variants(raw(a.B, row))


@pytest.mark.parametrize('i,value', [(0,'R5-00'),(0,'R5-07'),(1,'S5'),(3,'A'*16),(4,''),(5,'NaN'),
                                     (6,'1 2'),(7,'3.0'),(8,'1 / 2 / 3'),(8,'1/2/3/4'),(8,'1 / 2 / 3 / NaN'),(9,'')])
def test_bad_c(i,value):
    rows = crows()
    rows[1][i] = value
    with pytest.raises(a.Invalid):
        a.neighbours(raw(a.C, *rows))


def test_missing():
    with pytest.raises(a.Invalid, match='missing'):
        a.neighbours(raw(a.C, *crows()[1:]))


def test_cli_fake_only(tmp_path, monkeypatch, capsys):
    root, _ = setup_fake(tmp_path, monkeypatch)
    monkeypatch.setattr(a, 'ROOT', root)
    monkeypatch.setattr(a.sys, 'argv', ['reader', '--unknown'])
    assert a.main() == 2 and not (root / a.DEST).exists()
    monkeypatch.setattr(a.sys, 'argv', ['reader', '--author'])
    assert a.main() == 0
    assert a.main() == 1
    assert events(root)[-1]['status'] == 'SUCCESS'
    assert capsys.readouterr() == ('', '')


def test_literal_enumeration():
    ids = [(row[0], row[1]) for row in crows()]
    assert ids == [('R5-00','S6'), ('R5-01','S6'), ('R5-02','S6'), ('R5-03','S6'),
                   ('R5-04','S6'), ('R5-05','S6'), ('R5-06','S6'), ('R5-9','S5'), ('R5-10','S6')]
    assert a.VARIANTS == dict(ids)


@pytest.mark.parametrize('first,last', [('R5-10','R5-11'), ('R5-09','R5-10'),
                                         ('R5-10','R5-9'), ('R5-9','R5-11')])
def test_reject_alternate_lists(first, last):
    rows = crows()
    rows[-2][0], rows[-1][0] = first, last
    with pytest.raises(a.Invalid, match='variant'):
        a.neighbours(raw(a.C, *rows))
