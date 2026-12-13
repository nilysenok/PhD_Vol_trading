"""S-AL-DOC / S-AL-EVAL, тестировщик: число не вписано в генератор отчёта (№ 151, AL-M15): AST-сканер строк и float-констант `al_doc.py` / `al_eval.py`.
Допустимо: ссылки «разд. N.M», «п. N», имена наборов и форматы «%.3f»; недопустимо: десятичное число или «= N» в тексте, вписанное вручную. Сканер сам проверен на мутантах (вписанное число находится).
Находка этого листа (исправлена автором 14.11 13:32): `al_doc.NOT[2]` содержал «R = 64» (число повторов допуска вписано в текст); теперь «R = %d» из ключа `S.AL.SYN.R` (тест — ниже)."""
import ast
import json
import re
from pathlib import Path

import pytest

from models_v2.s18 import al_doc as D
from models_v2.s18 import al_eval as E

PAT = re.compile(r"(?<!разд\. )(?<!п\. )(?<![\w.,%])\d+[.,]\d+(?![\w]|[.,]\d)|=\s*\d+")


def typed(src: str) -> list:
    tree, out, doc = ast.parse(src), [], set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            doc.add(id(n.body[0].value))
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and id(n) not in doc:
            if isinstance(n.value, float) and n.value not in (0.0, 1.0) and abs(n.value) >= 1e-6:      # допуски сверки (1e-12) — не результаты
                out.append(n.value)
            elif isinstance(n.value, str):
                out += [m.group() for m in PAT.finditer(n.value)]
    return out


def test_scanner_catches_typed_numbers():
    base = Path(D.__file__).read_text(encoding="utf-8")
    for inj in ('X = "доля 0,336"\n', 'X = "R = 128"\n', "X = 0.15\n", 'X = "Δ −0.048 %"\n'):
        assert len(typed(base + inj)) == len(typed(base)) + 1, inj
    assert typed('X = "см. разд. 5.6 и п. 6, формат %.3f"\n') == []


def test_al_eval_has_no_typed_numbers():
    assert typed(Path(E.__file__).read_text(encoding="utf-8")) == []


def test_al_doc_has_no_typed_numbers():
    assert typed(Path(D.__file__).read_text(encoding="utf-8")) == []


OLDNAME = re.compile(r"Δe?\((AM|AMP)[−-]")


def test_series_names_in_generated_text_are_al_not_am():                           # дефект исправлен автором 14.11 (подписи AL/ALT/ALP, разд. 5.6)
    for m in (D, E):
        src = Path(m.__file__).read_text(encoding="utf-8")
        if m is E:
            src = src.split("OLD_LABELS = ")[0] + "\n".join(src.split("OLD_LABELS = ")[1].split("\n")[1:])     # таблица прежних подписей для `amend_labels` — не генератор текста
        assert not OLDNAME.search(src), m.__name__
        assert OLDNAME.search(src + '\nX = "Δ(AM−ALT) %s"\n') and OLDNAME.search(src + '\nX = "Δe(AM−AMP)"\n')       # мутант со старой подписью ловится


def test_generated_report_and_dec_have_no_am_names(tmp_path):
    import test_s18_al_doc_h as K
    w = K.world(tmp_path)
    assert not OLDNAME.search(K.write_report(w)) and not OLDNAME.search((w["rep"] / "S_AL_DEC.csv").read_text(encoding="utf-8"))


def test_r_in_text_comes_from_key_not_from_generator(tmp_path):                      # находка исправлена автором 14.11 13:32: «R = %d» из S.AL.SYN.R
    import test_s18_al_doc_h as K
    w = K.world(tmp_path)
    j = json.loads(w["ck"].read_text(encoding="utf-8"))
    j["S.AL.SYN"]["R"] = 77
    K.H.dump(w["ck"], j)
    assert "число повторов R = 77 достаточно" in D.current(w["rep"], w["ck"], trials=w["t"])
