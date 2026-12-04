"""Лист H5, правки по замечаниям проверки (VERIFY_H5.md, п. 6.2 и 6.4): замыкание кода расчёта ступени, файл независимой проверки (вердикт, sha256, дрейф), заготовка строки
`VERIFY_STATUS_ITOG.csv`. Синтетика с известным ответом; мутанты — копия модуля во временном каталоге теста (тест падает, если фрагмент мутации не найден)."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

from models_v2.gl3v.lest_xg5 import spec as S
from models_v2.gl3v.xgbfix import h5_calc as C, h5_main as M, h5_pack as P

SRC, SRC_MAIN = Path(P.__file__), Path(M.__file__)
need = pytest.mark.skipif(not (C.OUT / "h5_verify.csv").exists(), reason="csv пакета ещё не записаны (`h5_main --write`)")
ENTRY = ("models_v2.gl3v.pkg.entry",)
TREE = {
    "models_v2/gl3v/__init__.py": "", "models_v2/gl3v/pkg/__init__.py": "X = 1\n", "models_v2/gl3v/common/__init__.py": "Y = 2\n",
    "models_v2/gl3v/pkg/entry.py": "import numpy\nfrom . import sibling\nfrom ..common import util\n\n\ndef f():\n    from models_v2.gl3v.pkg import lazy\n    return lazy\n",
    "models_v2/gl3v/pkg/sibling.py": "import models_v2.gl3v.common.deep\n", "models_v2/gl3v/pkg/lazy.py": "L = 1\n", "models_v2/gl3v/common/util.py": "U = 1\n", "models_v2/gl3v/common/deep.py": "D = 1\n",
    "models_v2/gl3v/common/orphan.py": "import models_v2.gl3v.pkg.entry\n",  # ссылается на вход, но на него никто не ссылается: в замыкание не входит
}
EXPECT = sorted(k for k in TREE if not k.endswith("orphan.py"))
TEXT = """воспроизведено с замечаниями — всё сошлось; есть оговорки.

# VERIFY_X — заголовок

## 1. Числа: автор — мои
Окна: dev.
Источники: a.csv.

| Число | Автор | Мои |
|---|---|---|
| А | 1 | 1 |

Хвост после таблицы не цитируется.

## 2. Переобучение
- Прогнозы: 100 строк совпали.
- Деревья равны.

- Отдельный абзац не цитируется.

## 6. Замечания по убыванию важности
1. **Первое.** Текст.
2. Второе.

## 7. Что не проверено
- Нечто одно.
- Нечто другое.
"""
SHA = hashlib.sha256(TEXT.encode()).hexdigest()


def make_tree(root: Path) -> Path:
    for rel, txt in TREE.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(txt, encoding="utf-8")
    return root


def load_mut(tmp: Path, old: str, new: str, src: Path = SRC, name: str = "h5_pack_mut"):
    text = src.read_text(encoding="utf-8")
    assert old in text, f"мутант не отличается от честного пути: нет фрагмента {old!r}"
    p = tmp / f"{name}.py"
    p.write_text(text.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prop_closure(mod, root: Path) -> bool:
    """Замыкание синтетического дерева = известный ответ (относительные и функциональные импорты, `from пакет import модуль`, `__init__.py` пакетов; чужие и «сироты» не входят); sha — от содержимого."""
    files = mod.closure(ENTRY, root)
    s0 = mod.closure_sha(files, root)
    (root / "models_v2/gl3v/common/orphan.py").write_text("import models_v2.gl3v.pkg.entry  # правка сироты\n", encoding="utf-8")
    s1 = mod.closure_sha(files, root)
    (root / "models_v2/gl3v/common/deep.py").write_text("D = 2\n", encoding="utf-8")
    s2 = mod.closure_sha(files, root)
    (root / "models_v2/gl3v/common/deep.py").write_text("D = 1\n", encoding="utf-8")
    return files == EXPECT and s0 == s1 and s1 != s2


def prop_verify(mod) -> bool:
    """Строки файла проверки: вердикт самый длинный из подходящих; по разделам — первый блок, таблица только у «Числа», замечания и «не проверено» дословно; заготовка строки статуса."""
    rows = mod.verify_rows(TEXT, SHA)
    of = lambda k: [(r["section"][:1], r["text"]) for r in rows if r["kind"] == k]  # noqa: E731
    st = mod.status_row(rows)
    return (mod.verdict_of(TEXT) == "воспроизведено с замечаниями" and mod.verdict_of("воспроизведено — ок") == "воспроизведено" and mod.verdict_of("не воспроизведено — нет") == "не воспроизведено"
            and mod.verdict_of("") == "" and mod.verdict_of("что-то иное") == ""
            and of("file") == [("", mod.VERIFY_REL)] and of("sha256") == [("", SHA)] and of("block") == [("1", "Окна: dev."), ("1", "Источники: a.csv."), ("2", "- Прогнозы: 100 строк совпали."), ("2", "- Деревья равны.")]
            and of("table") == [("1", "| Число | Автор | Мои |"), ("1", "|---|---|---|"), ("1", "| А | 1 | 1 |")] and [t for _, t in of("remark")] == ["1. **Первое.** Текст.", "2. Второе."]
            and [t for _, t in of("notchecked")] == ["- Нечто одно.", "- Нечто другое."]
            and st["вердикт"] == "воспроизведено с замечаниями" and st["sha256"] == SHA and st["примечание"] == f"{mod.VERIFY_REL}: всё сошлось; есть оговорки.")


def prop_drift(mod) -> bool:
    rows = mod.verify_rows(TEXT, SHA)
    other = hashlib.sha256(b"x").hexdigest()
    msg = mod.verify_drift(rows, other)
    return mod.verify_drift(rows, SHA) is None and msg is not None and mod.VERIFY_REL in msg and SHA[:12] in msg and other[:12] in msg and "изменился после сборки пакета" in msg


# ---- замыкание ---------------------------------------------------------------------------------------------------------------------------------------------------------
def test_closure_known_answer_on_synthetic_tree(tmp_path):
    assert prop_closure(P, make_tree(tmp_path))


@pytest.mark.parametrize("old,new", [
    ('    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):', '    for n in ast.parse(path.read_text(encoding="utf-8")).body:'),  # импорты внутри функций не видны
    ("            if n.level:", "            if False:"),  # относительные импорты не разбираются
    ('            out += [base] + [f"{base}.{a.name}" for a in n.names]', "            out += [base]"),  # `from пакет import модуль` не ведёт к модулю
    ('    return [".".join(parts[:i]) for i in range(len(PKG.split(".")), len(parts) + 1)]', "    return [name]"),  # `__init__.py` пакетов не входят
    ('h.update(f"{f}:".encode() + (Path(root) / f).read_bytes())', 'h.update(f"{f}:".encode())'),  # sha не зависит от содержимого файлов
])
def test_mutants_of_closure_are_caught(tmp_path, old, new):
    mut = tmp_path / "mut"
    mut.mkdir()
    assert not prop_closure(load_mut(mut, old, new), make_tree(tmp_path / "tree"))


def test_real_closure_covers_training_path_and_old_and_extended_lists():
    f = P.closure(root=S.ROOT)
    old = {f"models_v2/gl3v/lest_xg5/{n}" for n in S.CODE_FILES} | {f"models_v2/gl3v/{n}" for n in S.EXT}
    assert {"models_v2/gl3v/t2/core.py", "models_v2/gl3v/t2/spec.py", "models_v2/gl3v/lest_xg5/run.py", "models_v2/gl3v/lest_xg5/report.py"} <= set(f)
    assert old <= set(f) and all((S.ROOT / x).is_file() for x in f) and not [x for x in f if "xgbfix" in x]
    assert len({S.code_sha(), C.ext_code_sha(), P.closure_sha(f, S.ROOT)}) == 3


def test_real_order_file_is_the_one_the_training_code_reads():
    assert C.T2C.ORDER == S.ROOT / "data/regen/gl3v/T2/x0_order.parquet" and P.xgboost_version().count(".") >= 1


# ---- файл независимой проверки ---------------------------------------------------------------------------------------------------------------------------------------------
def test_verify_rows_known_answer_on_synthetic_text():
    assert prop_verify(P)


@pytest.mark.parametrize("old,new", [
    ('VERDICTS = ("воспроизведено с замечаниями", "не воспроизведено", "воспроизведено")', 'VERDICTS = ("воспроизведено", "не воспроизведено", "воспроизведено с замечаниями")'),  # короткий вердикт раньше длинного
    ("        elif blk:\n            break\n", "        elif blk:\n            continue\n"),  # цитируется не только первый абзац
    ('        if "Замечания" in title:', "        if False:"),
    ('            if any(t in title for t in TABLE_SECTIONS):', "            if False:"),
    ('(head.split(" — ", 1)[1] if " — " in head else head)', "head"),
])
def test_mutants_of_verify_rows_are_caught(tmp_path, old, new):
    assert not prop_verify(load_mut(tmp_path, old, new))


def test_drift_message_is_understandable_and_silent_when_equal():
    assert prop_drift(P)


@pytest.mark.parametrize("old,new", [("    if rec == current_sha:", "    if True:"), ("current_sha[:12] or '—'", "rec[:12] or '—'")])
def test_mutants_of_drift_are_caught(tmp_path, old, new):
    assert not prop_drift(load_mut(tmp_path, old, new))


def test_verify_file_name_is_exact_case_and_exists():
    names = os.listdir(S.ROOT / Path(P.VERIFY_REL).parent)  # листинг каталога — регистр точный и на macOS
    assert P.VERIFY_REL == "docs/plany/xgb/proverki/VERIFY_H5.md" and "VERIFY_H5.md" in names and "VERIFY_h5.md" not in names


def test_real_t_verify_sha_and_verdict_come_from_the_file():
    cols, rows = C.t_verify()
    p = S.ROOT / P.VERIFY_REL
    by = {r["kind"]: r["text"] for r in rows if r["kind"] in ("file", "sha256", "verdict", "head")}
    assert cols == ["kind", "section", "text"] and by["file"] == P.VERIFY_REL and by["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert by["verdict"] in P.VERDICTS and p.read_text(encoding="utf-8").startswith(by["verdict"]) and by["head"] == p.read_text(encoding="utf-8").splitlines()[0]


def test_drift_function_of_main_for_changed_and_unchanged_file(tmp_path, monkeypatch):
    f = tmp_path / "VERIFY_H5.md"
    f.write_text(TEXT, encoding="utf-8")
    monkeypatch.setattr(P, "VERIFY_REL", str(f))  # абсолютный путь: `S.ROOT / abs` = abs
    disk = {"h5_verify.csv": P.verify_rows(TEXT, SHA)}
    assert M.drift(disk) is None
    f.write_text(TEXT + "\nдобавлено после сборки\n", encoding="utf-8")
    assert "изменился после сборки пакета" in M.drift(disk)


def prop_check_first_line(main_mod, tmp_path, monkeypatch, capsys) -> bool:
    """`check()` при изменённом файле проверки первой строкой пишет понятное сообщение и возвращает 1 (пересчёт таблиц подменён пустым — быстро; полный `--check` — гейт G16)."""
    f = tmp_path / "VERIFY_H5.md"
    f.write_text((S.ROOT / P.VERIFY_REL).read_text(encoding="utf-8") + "\nправка после сборки\n", encoding="utf-8")
    monkeypatch.setattr(P, "VERIFY_REL", str(f))
    monkeypatch.setattr(C, "compute", lambda *a, **k: {})  # `compute(frozen)`: снимок с диска
    rc = main_mod.check()
    first = capsys.readouterr().out.splitlines()[0]
    return rc == 1 and "изменился после сборки пакета" in first and str(f) in first


@need
def test_check_names_changed_verify_file_first(tmp_path, monkeypatch, capsys):
    assert prop_check_first_line(M, tmp_path, monkeypatch, capsys)


@need
def test_mutant_check_without_drift_is_caught(tmp_path, monkeypatch, capsys):
    m = load_mut(tmp_path, "    if d:\n        bad.append(d)\n", "    if False:\n        bad.append(d)\n", SRC_MAIN, "models_v2.gl3v.xgbfix.h5_main_mut")
    assert not prop_check_first_line(m, tmp_path, monkeypatch, capsys)


@need
def test_g4_closure_clean_on_package_and_catches_changes():
    import json
    z = json.loads((C.OUT / "ZAMOROZKA.json").read_text(encoding="utf-8"))
    assert M.g4_closure(z) == []
    assert M.g4_closure({**z, "code_sha_closure": "0" * 64}) and M.g4_closure({**z, "x0_order": {**z["x0_order"], "sha256": "0" * 64}}) and M.g4_closure({**z, "xgboost_version": "0.0.0"})
    assert M.g4_closure({**z, "code_files_closure": [r for r in z["code_files_closure"] if not r["file"].endswith("t2/spec.py")]})
