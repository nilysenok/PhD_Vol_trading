"""S-TA-EVAL, тестировщик: `--check` только читает (TA-M10, № 123; снимок — по файлам, не каталогам), ключ `S.TA.eval` раньше таблиц с p (№ 30, 145/147), подменённое число в CSV ловит `--check`, E.G2 (`--check-dec`: TA-DEC из записанных таблиц).
Проверки — функции `chk_*`: на честном коде проходят, на мутанте (копия исходника с заменой, monkeypatch) падают (pytest.raises). Подставной мир и CHECKPOINT — в tmp; боевые файлы не трогаются."""
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import ta_eval_world as W
from models_v2.s18 import ta_eval as E
from models_v2.s18 import ta_eval_cfg as C


@pytest.fixture(scope="module", autouse=True)
def real_untouched():
    before = W.real_state()
    yield
    assert W.real_state() == before


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("ta_key"), mp)
    W.activate(w, mp)
    cp, rep = w["tmp"] / "done" / "CHECKPOINT.json", w["tmp"] / "done" / "rep"
    rep.mkdir(parents=True)
    cp.write_text(w["cp"].read_text(encoding="utf-8"), encoding="utf-8")
    E.write(rep, cp, w["tadir"], w["rck"], w["rcd"])
    w["done"] = (cp, rep)
    mp.undo()
    return w


def _args(w, cp, rep):
    return (rep, cp, w["tadir"], w["rck"], w["rcd"])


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
        if self.name.startswith("S_TA_"):
            log.append(C.KEY in json.loads(cp.read_text(encoding="utf-8")))
        return orig(self, data, *a, **k)
    mp.setattr(Path, "write_text", spy)
    E.write(*_args(world, cp, rep))
    assert len(log) == 10 and all(log), "ключ S.TA.eval записан позже таблиц с p (№ 30)"


SWAP = [("    merge_checkpoint(ckpt, t, tx, inp, tadir=tadir, rck=rck, rcd=rcd)", "    pass"),
        ('        (rep / k).write_text(v, encoding="utf-8")\n    return t\n', '        (rep / k).write_text(v, encoding="utf-8")\n    merge_checkpoint(ckpt, t, tx, inp, tadir=tadir, rck=rck, rcd=rcd)\n    return t\n')]


def test_key_written_before_tables(world, monkeypatch, tmp_path):
    chk_key_first(world, monkeypatch, tmp_path)


def test_key_after_tables_mutation_caught(world, monkeypatch, tmp_path):
    W.mutate(monkeypatch, "ta_eval", SWAP, tmp_path)
    with pytest.raises(AssertionError, match="позже таблиц"):
        chk_key_first(world, monkeypatch, tmp_path / "m")


def _files(cp, rep):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, *rep.iterdir()]}


def chk_readonly(world, mp, tmp_path):
    W.activate(world, mp)
    cp, rep = _clone(world, tmp_path)
    before, bad = _files(cp, rep), E.check(*_args(world, cp, rep))
    assert bad == [] and _files(cp, rep) == before, bad
    bad = E.check_dec(*_args(world, cp, rep))
    assert bad == [] and _files(cp, rep) == before, bad


def test_check_is_readonly(world, monkeypatch, tmp_path):
    chk_readonly(world, monkeypatch, tmp_path)


PRE = "    return p_const() + p_dates(inp) + p_qlike(t, inp) + p_stats(t, inp) + p_dec(t, inp) + p_change(t, inp) + p_key(t, rep, ckpt, tx)"
WRITE = {"m10_rewrites_table": '    (rep / "S_TA_CHANGE.csv").write_text("x", encoding="utf-8")\n',
         "m10_new_file": '    (rep / "S_TA_REPORT.md").write_text("x", encoding="utf-8")\n',
         "m10_touches_checkpoint": '    ckpt.write_text(ckpt.read_text(encoding="utf-8") + " ", encoding="utf-8")\n'}


@pytest.mark.parametrize("nm", list(WRITE))
def test_check_writes_mutation_caught(world, monkeypatch, tmp_path, nm):     # TA-M10: мутант действительно пишет (иначе тест неразличим, № 184)
    W.mutate(monkeypatch, "ta_eval_chk", [(PRE, WRITE[nm] + PRE)], tmp_path)
    W.activate(world, monkeypatch)
    cp, rep = _clone(world, tmp_path / "x")
    before = _files(cp, rep)
    bad = E.check(*_args(world, cp, rep))
    assert _files(cp, rep) != before          # мутант действительно пишет (снимок по файлам: изменён файл, добавлен файл или изменён CHECKPOINT)
    assert any("изменил выходы" in b for b in bad), bad          # и `--check` это видит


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
    line = '    bad += ["ключ S.TA.eval позже самой ранней таблицы"] * (first is not None and pt(k["written_at"]) > first.replace(microsecond=0) + dt.timedelta(seconds=1))\n'
    W.mutate(monkeypatch, "ta_eval_chk", [(line, "")], tmp_path)
    with pytest.raises(AssertionError, match="не пойман"):
        chk_late_key(world, monkeypatch, tmp_path / "m")


def _set_cell(p, col, match, value=None, k=1.0001):
    """Правит одну ячейку сырой строки CSV: строка, где cells[match[0]] == match[1]; value — новое значение, иначе число × k (k = 1.0 — перезапись той же строки, контроль)."""
    lines = p.read_text(encoding="utf-8").split("\n")
    h = next(i for i, l in enumerate(lines) if not l.startswith("#"))
    head = next(csv.reader([lines[h]]))
    j, jm = head.index(col), head.index(match[0])
    for i in range(h + 1, len(lines)):
        cells = next(csv.reader([lines[i]])) if lines[i] else []
        if len(cells) == len(head) and cells[jm] == match[1] and (value is not None or (cells[j] not in ("", "nan") and float(cells[j]) not in (0.0, np.inf, -np.inf))):
            cells[j] = value if value is not None else cells[j] if k == 1.0 else "%.12g" % (float(cells[j]) * k)
            buf = io.StringIO()
            csv.writer(buf, lineterminator="").writerow(cells)
            lines[i] = buf.getvalue()
            p.write_text("\n".join(lines), encoding="utf-8")
            return
    raise AssertionError("строка не найдена: %s %s" % (col, match))


TAMPER = [("TABLE", "qlike", ("series", "S-TA")), ("STATS", "p_holm_N", ("base", "X1")), ("STATS", "delta_pct", ("base", "S-RCK")), ("YEARS", "contrib_pct", ("period", "2019")), ("DEC", "value", ("id", "H-TA1")), ("CHANGE", "value", ("key", "sd")),
          ("SPA", "T", ("kind", "family"))]          # PARAMS / GUARD — той же проверкой «все 10 таблиц = пересчёту»; убраны ради лимита хука 300 с


def chk_substituted(world, mp, tmp_path, tab, col, match):
    W.activate(world, mp)
    cp, rep = _clone(world, tmp_path)
    if tab == "TABLE":          # контроль «перезапись без изменения числа — не ошибка» — на одной таблице (время прогона: хук держит лимит 300 с)
        _set_cell(rep / ("S_TA_%s.csv" % tab), col, match, k=1.0)
        assert E.check(*_args(world, cp, rep)) == []
    _set_cell(rep / ("S_TA_%s.csv" % tab), col, match)
    assert any("таблицы ≠ пересчёту" in b for b in E.check(*_args(world, cp, rep))), "подмена числа в %s не поймана" % tab


@pytest.mark.parametrize("tab,col,match", TAMPER, ids=[t[0] for t in TAMPER])
def test_substituted_number_caught_by_check(world, monkeypatch, tmp_path, tab, col, match):
    chk_substituted(world, monkeypatch, tmp_path, tab, col, match)


def test_blind_check_mutation_caught(world, monkeypatch, tmp_path):
    src = 'bad = [] if all((rep / n).exists() and (rep / n).read_text(encoding="utf-8") == v for n, v in tx.items()) else ["таблицы ≠ пересчёту"]'
    W.mutate(monkeypatch, "ta_eval", [(src, "bad = []")], tmp_path)
    with pytest.raises(AssertionError, match="не поймана"):
        chk_substituted(world, monkeypatch, tmp_path / "m", "TABLE", "qlike", ("series", "S-TA"))


def chk_dec_from_tables(world, mp, tmp_path):
    """E.G2: записанное решение сверяется с выводом из таблиц. Подмена решения в DEC — ловится; подмена QLIKE S-TA в TABLE (S-TA хуже S-RCK → вывод TA-DEC-5) — ловится; p Холма в STATS — ловится."""
    W.activate(world, mp)
    cases = [("DEC", "value", ("id", "TA-DEC"), "TA-DEC-5"), ("DEC", "value", ("id", "ответ Ж-269"), "нет"), ("TABLE", "qlike", ("series", "S-TA"), "99"), ("STATS", "p_holm_N", ("base", "S-RCK"), "0.5")]
    for i, (tab, col, match, v) in enumerate(cases):
        cp, rep = _clone(world, tmp_path / str(i))
        assert E.check_dec(*_args(world, cp, rep)) == []
        _set_cell(rep / ("S_TA_%s.csv" % tab), col, match, value=v)
        assert E.check_dec(*_args(world, cp, rep)), "подмена %s.%s не поймана --check-dec" % (tab, col)


def test_check_dec_derives_decision_from_tables(world, monkeypatch, tmp_path):
    chk_dec_from_tables(world, monkeypatch, tmp_path)


def test_check_dec_blind_mutation_caught(world, monkeypatch, tmp_path):     # мутант сверяет решение само с собой (без вывода из таблиц)
    W.mutate(monkeypatch, "ta_eval_chk", [("    want = GD.dec_rows(tbl, g, st, {}).set_index(\"id\")", "    want = dec")], tmp_path)
    with pytest.raises(AssertionError, match="не поймана"):
        chk_dec_from_tables(world, monkeypatch, tmp_path / "m")
