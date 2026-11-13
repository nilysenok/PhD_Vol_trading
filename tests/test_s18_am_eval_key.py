"""S-AM-EVAL, тестировщик: `--check` только читает (AM-M8, № 123), ключ `S.AM.eval` раньше таблиц с p (№ 30), подменённое число в CSV ловится `--check`, AM-DEC-0 (допуск AM-SYN не пройден).
Проверки — функции `chk_*`: на честном коде проходят, на мутанте (копия исходника с заменой, подключена monkeypatch) падают (pytest.raises). Подставной мир и CHECKPOINT — в tmp; боевые файлы не трогаются."""
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import am_eval_world as W
from models_v2.s18 import am_eval as E
from models_v2.s18 import am_eval_cfg as C


@pytest.fixture(scope="module", autouse=True)
def real_untouched():
    f = lambda: (hashlib.sha256(C.CKPT.read_bytes()).hexdigest() if C.CKPT.exists() else None, sorted(p.name for p in C.REP.glob("S_AM_*")))
    before = f()
    yield
    assert f() == before


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("am_key"), mp)
    cp, rep = w["tmp"] / "done" / "CHECKPOINT.json", w["tmp"] / "done" / "rep"
    rep.mkdir(parents=True)
    cp.write_text(w["cp"].read_text(encoding="utf-8"), encoding="utf-8")
    E.write(rep, cp, w["amdir"], w["rck"], w["rcd"], w["feat"])
    w["done"] = (cp, rep)
    mp.undo()
    return w


def _args(w, cp, rep):
    return (rep, cp, w["amdir"], w["rck"], w["rcd"], w["feat"])


def _clone(w, tmp_path):
    cp, rep = tmp_path / "CHECKPOINT.json", tmp_path / "rep"
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copytree(w["done"][1], rep)
    shutil.copy(w["done"][0], cp)
    return cp, rep


def chk_key_first(world, mp, tmp_path):
    W.activate(world, mp)
    cp, rep, log, orig = tmp_path / "CHECKPOINT.json", tmp_path / "rep", [], Path.write_text
    rep.mkdir(parents=True)
    cp.write_text(world["cp"].read_text(encoding="utf-8"), encoding="utf-8")

    def spy(self, data, *a, **k):
        if self.name.startswith("S_AM_"):
            log.append(C.KEY in json.loads(cp.read_text(encoding="utf-8")))
        return orig(self, data, *a, **k)
    mp.setattr(Path, "write_text", spy)
    E.write(*(rep, cp, world["amdir"], world["rck"], world["rcd"], world["feat"]))
    assert len(log) == 11 and all(log), "ключ S.AM.eval записан позже таблиц с p (№ 30)"


SWAP = [("    merge_checkpoint(ckpt, t, tx, inp, amdir=amdir, rck=rck, rcd=rcd, feat=feat)", "    pass"),
        ('        (rep / k).write_text(v, encoding="utf-8")\n    return t\n', '        (rep / k).write_text(v, encoding="utf-8")\n    merge_checkpoint(ckpt, t, tx, inp, amdir=amdir, rck=rck, rcd=rcd, feat=feat)\n    return t\n')]


def test_key_written_before_tables(world, monkeypatch, tmp_path):
    chk_key_first(world, monkeypatch, tmp_path)


def test_key_after_tables_mutation_caught(world, monkeypatch, tmp_path):
    W.mutate(monkeypatch, "am_eval", SWAP, tmp_path)
    with pytest.raises(AssertionError, match="позже таблиц"):
        chk_key_first(world, monkeypatch, tmp_path / "m")


def chk_readonly(world, mp, tmp_path):
    W.activate(world, mp)
    cp, rep = _clone(world, tmp_path)
    h = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, *rep.iterdir()]}
    before, bad = h(), E.check(*_args(world, cp, rep))
    assert bad == [] and h() == before, bad


def test_check_is_readonly(world, monkeypatch, tmp_path):
    chk_readonly(world, monkeypatch, tmp_path)


def test_check_writes_mutation_caught(world, monkeypatch, tmp_path):     # AM-M8
    W.mutate(monkeypatch, "am_eval_chk", [("    return p_const() + p_dates(inp)", '    (rep / "S_AM_CHANGE.csv").write_text("x", encoding="utf-8")\n    return p_const() + p_dates(inp)')], tmp_path)
    with pytest.raises(AssertionError):
        chk_readonly(world, monkeypatch, tmp_path / "m")


def chk_late_key(world, mp, tmp_path):
    W.activate(world, mp)
    cp, rep = _clone(world, tmp_path)
    d = json.loads(cp.read_text(encoding="utf-8"))
    d[C.KEY]["written_at"] = "01.01.2030 00:00:00"
    cp.write_text(json.dumps(d, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    assert any("позже" in b for b in E.check(*_args(world, cp, rep))), "ключ после таблиц не пойман"


def test_late_key_caught_by_check(world, monkeypatch, tmp_path):
    chk_late_key(world, monkeypatch, tmp_path)


def test_late_key_check_removed_mutation_caught(world, monkeypatch, tmp_path):
    line = '    bad += ["ключ S.AM.eval позже самой ранней таблицы"] * (first is not None and pt(k["written_at"]) > first.replace(microsecond=0) + dt.timedelta(seconds=1))\n'
    W.mutate(monkeypatch, "am_eval_chk", [(line, "")], tmp_path)
    with pytest.raises(AssertionError, match="не пойман"):
        chk_late_key(world, monkeypatch, tmp_path / "m")


TAMPER = [("TABLE", "qlike", 0), ("STATS", "p_holm_N", 0), ("YEARS", "contrib_pct", 20), ("DEC", "value", 0), ("CHANGE", "value", 0), ("PARAMS", "value", 0)]


def _tamper(p, col, row, k=1.0001):
    """Правит одну ячейку сырой строки CSV (k = 1.0 — контроль: перезапись той же строки). Строка — первая, начиная с `row`, где в колонке конечное ненулевое число."""
    lines = p.read_text(encoding="utf-8").split("\n")
    h = next(i for i, l in enumerate(lines) if not l.startswith("#"))
    j = next(csv.reader([lines[h]])).index(col)
    for i in range(h + 1 + row, len(lines)):
        cells = next(csv.reader([lines[i]]))
        try:
            v = float(cells[j])
        except ValueError:
            continue
        if np.isfinite(v) and v != 0.0:          # нулевое число подменой ×k не меняется
            break
    cells[j] = cells[j] if k == 1.0 else "%.12g" % (v * k)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(cells)
    lines[i] = buf.getvalue()
    p.write_text("\n".join(lines), encoding="utf-8")


def chk_substituted(world, mp, tmp_path, tab, col, row):
    W.activate(world, mp)
    cp, rep = _clone(world, tmp_path)
    _tamper(rep / ("S_AM_%s.csv" % tab), col, row, 1.0)                  # контроль: перезапись без изменения числа — не ошибка
    assert E.check(*_args(world, cp, rep)) == []
    _tamper(rep / ("S_AM_%s.csv" % tab), col, row)
    assert any("таблицы ≠ пересчёту" in b for b in E.check(*_args(world, cp, rep))), "подмена числа в %s не поймана" % tab


@pytest.mark.parametrize("tab,col,row", TAMPER, ids=[t[0] for t in TAMPER])
def test_substituted_number_caught_by_check(world, monkeypatch, tmp_path, tab, col, row):
    chk_substituted(world, monkeypatch, tmp_path, tab, col, row)


def test_blind_check_mutation_caught(world, monkeypatch, tmp_path):
    src = 'bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]'
    W.mutate(monkeypatch, "am_eval", [(src, "bad = []")], tmp_path)
    with pytest.raises(AssertionError, match="не поймана"):
        chk_substituted(world, monkeypatch, tmp_path / "m", "TABLE", "qlike", 0)

