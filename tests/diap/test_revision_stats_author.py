"""Artificial publications only."""
import json
import math
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_stats_author as a


@pytest.mark.parametrize('k', [1, 3, -1, -3])
def test_rounding(k):
    x = k/8192
    exact = k*5**12
    expected = exact//2+(exact//2 % 2)
    assert a.quantize(x) == expected
    assert a.quantize(math.nextafter(x, -math.inf)) == exact//2
    assert a.quantize(math.nextafter(x, math.inf)) == exact//2+1


def test_margin():
    assert a.margin([0., 0.])['neff'] is None
    assert a.margin([0., 0.])['share'] is None
    got = a.margin([1., -1.])
    assert got['neff'] == 2 and got['total'] == 0 and got['share'] == .5
    assert a.margin([.5, 1., -1.])['flip'] == [0, 1]


def test_cross():
    def row(u, d):
        return dict(U=[u], D=d)
    for k in (1, -1):
        assert a.compare(row(4*k, 8), 0, row(1*k, 1), 0) == k
        assert a.compare(row(k, 1), 0, row(0, 0), 0) == k
    assert a.compare(row(2, 4), 0, row(1, 1), 0) == 0


@pytest.mark.parametrize('b', [4, 7])
def test_signs(b):
    def item(q):
        return dict(q=q, Y={'values':[x/10**12 for x in q]})
    s = {'z':item([0]*7), 'a':item([1]*7), 'c':item([1]+[0]*6), 'd':item([-1]*7)}
    g = a.grid(s, b, [])
    s['b'] = s['a']
    dup = a.grid(s, b, [])
    assert g['winners'] == dup['winners']
    assert g['winners'][0] == 'a'
    r = g['rows']
    assert r['z']['n'] == r['d']['n'] == 1 << b
    assert r['z']['zeros_grid'] == b
    assert r['c']['n'] == 1 << (b-1)
    assert r['a']['n'] == 1 and r['a']['holm'] == 4
    assert all(v['nmax'] >= v['n'] for v in r.values())


def synthetic(root, monkeypatch, delta=0.):
    def save(rel, data):
        file = root/rel
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(data))
        return a.digest(file.read_bytes())

    def book(v):
        return dict(years=dict(zip(a.Y, [v]+[0]*6)), tickers=dict(zip(a.P, [v]+[0]*16)))
    monkeypatch.setattr(a, 'CARD_SHA', save(a.CARD, {}))
    files = {}
    for side in 'AB':
        v = 8.5e-12+(delta if side == 'B' else 0.)
        records = {f'C{i}:'+s:book(v) for i in a.EARLY for s in a.SIX}
        if side == 'A':
            p = 'state/retro_detail.json'
            records = {k:dict(slices=w) for k,w in records.items()}
        else:
            p = 'state/retro_check_slices.json'
        files[p] = [save(p, records)]
        for i in a.LATE:
            variant = 'author_01/analysis' if side == 'A' else ('check_02' if i == 124 else 'check')
            p = f'state/analiz{i}_{variant}.json'
            books = {k:dict(slices=book(1.)) for k in a.SIX+a.REF}
            files[p] = [save(p, dict(books=books))]
    monkeypatch.setattr(a, 'LOCK', save(a.INDEX, dict(json=files)))


def test_integrated(tmp_path, monkeypatch):
    synthetic(tmp_path, monkeypatch, 1e-13)
    a.run(tmp_path)
    folder = tmp_path/a.OUT
    journal = [json.loads(v) for v in (folder/'journal.jsonl').read_text().splitlines()]
    assert [r['status'] for r in journal] == ['START', 'SUCCESS']
    payload = (folder/'result.json').read_bytes()
    assert a.digest(payload) == journal[1]['sha256']
    r = json.loads(payload)
    assert len(r['inputs']) == 11 and r['m'] == len(r['A']['rows']) == 156
    assert r['A']['rows']['C124:S5-1~REF118-S5']['P']['total'] == 0
    assert r['A']['grids']['B7']['rows']['C101:S6-3']['changed'] == [0]
    assert len(r['differences']['q']) == 114 and r['differences']['sign'] == []
    with pytest.raises(FileExistsError):
        a.run(tmp_path)


@pytest.mark.parametrize('bad', ['data','link','index','delta','card'])
def test_stop(tmp_path, monkeypatch, bad):
    synthetic(tmp_path, monkeypatch, 1e-9 if bad=='delta' else 0.)
    if bad!='delta':
        p = tmp_path/{'index':a.INDEX,'card':a.CARD}.get(bad,'state/retro_detail.json')
        if bad=='link':
            moved = p.rename(p.with_suffix('.copy'))
            p.symlink_to(moved)
        else:
            p.write_bytes(b'broken')
    with pytest.raises((ValueError, OSError)):
        a.run(tmp_path)
    journal = [json.loads(v) for v in (tmp_path/a.OUT/'journal.jsonl').read_text().splitlines()]
    assert [v['status'] for v in journal] == ['START','ERROR']
    assert not (tmp_path/a.OUT/'result.json').exists()


@pytest.mark.parametrize('v', [False, '0', None, math.inf, math.nan])
def test_bad(v):
    with pytest.raises(ValueError):
        a.axes(dict(years=dict.fromkeys(a.Y,v), tickers=dict.fromkeys(a.P,0)))


def test_schema():
    with pytest.raises(ValueError):
        a.unique([('a',1), ('a',2)])
    with pytest.raises(ValueError):
        a.axes(dict(years={}, tickers={}))
    with pytest.raises(ValueError):
        a.axes(dict(years=dict.fromkeys(a.Y,1), tickers=dict.fromkeys(a.P,0)))
