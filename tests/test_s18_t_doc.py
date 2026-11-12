"""S-T-DOC (Ж-262, Ж-263), тестировщик: отчёт `S_TL_REPORT.md` (`t_doc`) по `S_T_SPEC.md` разд. 9.4–9.6, 11.5. Настоящие таблицы `S_TL_*.csv`, `S_T_C0.csv`, ключ CHECKPOINT только читаются; мутации — в tmp-копии.
Мутации: подменённое число в отчёте и в `S_TL_*.csv` (№ 125, 138); «лучше/хуже» и знак Δ (№ 125, 140); «подтверждено» при p Холма ≥ 0,05 (№ 158); число, вписанное в текст генератора (№ 138);
снято раскрытие W.G6 / нет отрицания у «восстановлен / надёжно / идентифицирован» (№ 180, Ж-261); пропала первая строка (разд. 9.6); `--check` пишет файл (№ 123). Файлы прежнего этапа S_T_TABLE и др. не читаются.
Допущение об API (как у `b10_doc`): `check(rep, ckpt) -> list` (пусто = ок), `current(rep, ckpt) -> str`, `REPORT` — имя отчёта."""
import ast
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from models_v2.s18 import t_doc as D
from models_v2.s18 import t_eval as E

REP, CKPT, ROOT = E.REP, E.CKPT, E.ROOT
NAME = "S_TL_REPORT.md"
MARK = E.MARK
NEG = re.compile(r"(\bне\b|\bнет\b|\bбез\b|\bни\b)[^.;\n]{0,60}$", re.I)
CLAIMS = re.compile(r"восстановлен|надёжно|идентифицирован", re.I)


def claims(text: str) -> list:
    """утверждения без отрицания в предшествующих 60 знаках предложения"""
    return [text[max(0, m.start() - 70): m.end() + 20] for m in CLAIMS.finditer(text) if not NEG.search(text[max(0, m.start() - 70): m.start()])]


def sha(paths) -> dict:
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


@pytest.fixture(scope="module")
def real():
    return (REP / NAME).read_text(encoding="utf-8")


@pytest.fixture
def rep(tmp_path):
    r = tmp_path / "rep"
    r.mkdir()
    for pat in ("S_TL_*.csv", "S_T_C0.csv", "S_T_DATA.md", "GATES_T_*.md", NAME):
        for p in REP.glob(pat):
            shutil.copyfile(p, r / p.name)
    return r


def bad(rep) -> list:
    return D.check(rep, CKPT)


def test_real_report_passes_check_and_equals_rebuild(rep, real):
    assert bad(rep) == []
    assert real == D.current(rep, CKPT)
    assert D.REPORT == NAME


def test_first_line_is_mark_and_bounds_present(real):
    assert real.startswith("# " + MARK) or real.split("\n")[0].lstrip("# ").startswith(MARK)
    assert "гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10" in real.split("\n")[0]
    assert "2018-01-04" in real and "2026-11-10" in real and "2198" in real


def test_mut_first_line_missing_caught(rep):
    t = (rep / NAME).read_text(encoding="utf-8")
    (rep / NAME).write_text("\n".join(t.split("\n")[1:]), encoding="utf-8")
    assert bad(rep)
    (rep / NAME).write_text(t.replace("гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10", "гипотеза выбрана заранее", 1), encoding="utf-8")
    assert bad(rep)


def test_wg6_disclosure_before_conclusions(real):
    i = real.find("W.G6")
    assert 0 <= i
    for w in ("Таблица рядов", "T-DEC", "H-T1", "DM", "Холм"):
        j = real.find(w)
        assert j < 0 or i < j, w                                   # раскрытие раньше любых выводов и таблиц
    head = real[:real.find("W.G6") + 600]
    assert "красн" in head.lower() and "δ" in head and "S_TL" in real and "amended" in real
    assert "0,496" in real or "0.496" in real


def test_mut_wg6_disclosure_removed_or_moved_caught(rep):
    t = (rep / NAME).read_text(encoding="utf-8")
    (rep / NAME).write_text(t.replace("W.G6", "W.GX").replace("красный", "зелёный"), encoding="utf-8")
    assert bad(rep)
    # раскрытие перенесено после выводов: первый абзац с W.G6 вынесен в конец
    paras = t.split("\n\n")
    k = next(i for i, p in enumerate(paras) if "W.G6" in p and i > 0)
    moved = paras[:k] + paras[k + 1:] + [paras[k]]
    (rep / NAME).write_text("\n\n".join(moved), encoding="utf-8")
    assert bad(rep)


def test_report_and_csv_have_no_claims_of_recovered_parameters(real):
    assert claims(real) == []
    for c in REP.glob("S_TL_*.csv"):
        assert claims(c.read_text(encoding="utf-8")) == [], c.name
    assert "эквивалент" not in real.lower()
    assert claims("δ̂ восстановлены") and claims("параметры надёжно оценены") and claims("параметры идентифицированы")
    assert claims("δ̂ не называются восстановленными") == [] and claims("параметры не идентифицированы") == []
    assert claims("Параметры восстановлены; идентифицируемость не подтверждена") != []


@pytest.mark.parametrize("phrase", ["Параметры δ̂ восстановлены.", "Параметры надёжно оценены.", "Параметры идентифицированы."])
def test_mut_claim_without_negation_caught_by_check(rep, phrase):
    t = (rep / NAME).read_text(encoding="utf-8")
    (rep / NAME).write_text(t.rstrip("\n") + "\n\n" + phrase + "\n", encoding="utf-8")
    assert claims((rep / NAME).read_text(encoding="utf-8")) and bad(rep)


def test_mut_wg6_note_removed_from_parameters_section_caught(rep, real):
    t = (rep / NAME).read_text(encoding="utf-8")
    n = t.count("W.G6")
    assert n >= 2                                                    # раскрытие + пометка у параметров
    i = t.rfind("W.G6")
    (rep / NAME).write_text(t[:i] + "W.GX" + t[i + 4:], encoding="utf-8")
    assert bad(rep)


def test_mut_substituted_number_in_report_caught(rep):
    d = pd.read_csv(rep / "S_TL_TABLE.csv", comment="#").set_index("series")
    q = "%.6f" % d.loc["S-RCKT", "qlike"]
    t = (rep / NAME).read_text(encoding="utf-8")
    assert q in t
    (rep / NAME).write_text(t.replace(q, "%.6f" % (d.loc["S-RCKT", "qlike"] + 1e-6), 1), encoding="utf-8")
    assert bad(rep)
    (rep / NAME).write_text(t.replace("n = 2198", "n = 2199", 1), encoding="utf-8")
    assert bad(rep)
    (rep / NAME).write_text(t.replace("868", "867", 1), encoding="utf-8")
    assert bad(rep)
    (rep / NAME).write_text(t, encoding="utf-8")
    assert bad(rep) == []


@pytest.mark.parametrize("table,col,key", [("S_TL_TABLE.csv", "qlike", "S-RCKT"), ("S_TL_TABLE.csv", "d_S-RCK_pct", "S-RCKT"), ("S_TL_STATS.csv", "delta_pct", "S-RCKT")])
def test_mut_substituted_number_in_csv_caught(rep, table, col, key):
    lines = (rep / table).read_text(encoding="utf-8").split("\n")
    h = next(k for k, l in enumerate(lines) if not l.startswith("#"))
    hdr = lines[h].split(",")
    ci, si = hdr.index(col), hdr.index("series")
    j = next(k for k in range(h + 1, len(lines)) if lines[k].split(",")[si] == key and lines[k].split(",")[ci] not in ("", "0"))
    f = lines[j].split(",")
    f[ci] = "%.12g" % (float(f[ci]) * 1.0001 + 1e-6)
    lines[j] = ",".join(f)
    (rep / table).write_text("\n".join(lines), encoding="utf-8")
    assert bad(rep)                                                  # отчёт прежний, таблица подменена


def test_mut_flipped_better_worse_and_delta_sign_caught(rep):
    t = (rep / NAME).read_text(encoding="utf-8")
    assert "численно лучше" in t or "лучше" in t
    (rep / NAME).write_text(t.replace("численно лучше", "численно не лучше", 1) if "численно лучше" in t else t.replace("лучше", "хуже", 1), encoding="utf-8")
    assert bad(rep)
    m = re.search(r"-\d+\.\d{3,}", t)
    assert m
    (rep / NAME).write_text(t.replace(m.group(0), m.group(0)[1:], 1), encoding="utf-8")                  # знак Δ
    assert bad(rep)
    (rep / NAME).write_text(t, encoding="utf-8")
    assert bad(rep) == []


def test_mut_confirmed_at_holm_p_ge_005_caught(rep):
    st = pd.read_csv(REP / "S_TL_STATS.csv", comment="#")
    m = st[st["kind"] == "main"]
    assert (m["p_holm_N"] >= 0.05).all()                              # на настоящих данных подтверждения нет
    t = (rep / NAME).read_text(encoding="utf-8")
    assert "не подтверждено" in t
    (rep / NAME).write_text(t.replace("не подтверждено", "подтверждено", 1), encoding="utf-8")
    assert bad(rep)
    (rep / NAME).write_text(t.replace("не подтверждено", "подтверждено"), encoding="utf-8")
    assert bad(rep)
    (rep / NAME).write_text(t + "\nN1.6 эквивалентен S-RCK.\n", encoding="utf-8")
    assert bad(rep)


def _hand(src: str) -> list:
    ok = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|\d{4}[–-]\d{4})$")
    out = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and n.value not in (0.05, 0.5, 0.8, 0.9, 0.95, 1.0, 0.0, 0.1):
            out.append(n.value)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and not ok.match(n.value):
            out += re.findall(r"(?<![\w.])[+−-]?\d+\.\d{3,}(?![\w])", n.value)
    return out


def test_generator_has_no_hand_typed_numbers_and_scanner_catches_mutant():
    files = sorted(Path(D.__file__).parent.glob("t_doc*.py"))
    assert files
    for p in files:
        assert _hand(p.read_text(encoding="utf-8")) == [], p.name
    assert _hand("x = 'Δ = -0.1234'") == ["-0.1234"] and _hand("x = 0.2150") == [0.215] and _hand("x = 0.05") == []


def test_mut_number_typed_into_generator_caught(rep):
    t = D.current(rep, CKPT)
    (rep / NAME).write_text(t.rstrip("\n") + "\n\nВписанная вручную Δ = -0.1234 % базы.\n", encoding="utf-8")
    assert bad(rep)                                                  # настоящий генератор числа не воспроизводит


def test_check_is_read_only_in_copy_and_for_real_cli():
    before = sha(list(REP.glob("S_TL_*.csv")) + [REP / NAME, CKPT, REP / "S_T_C0.csv"])
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.t_doc", "--check"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]
    assert sha(list(REP.glob("S_TL_*.csv")) + [REP / NAME, CKPT, REP / "S_T_C0.csv"]) == before


def test_check_in_copy_changes_nothing_and_missing_report_refused(rep):
    before = {p.name: p.read_bytes() for p in rep.glob("*")}
    assert bad(rep) == []
    assert {p.name: p.read_bytes() for p in rep.glob("*")} == before
    (rep / NAME).unlink()
    assert bad(rep)


def test_write_detector_known_answer(tmp_path):
    """детектор записи: `--check`, меняющий файл, виден по хэшам до/после (мутация № 123)"""
    f = tmp_path / "x.md"
    f.write_text("a", encoding="utf-8")
    h0 = sha([f])
    f.write_text("b", encoding="utf-8")
    assert sha([f]) != h0
