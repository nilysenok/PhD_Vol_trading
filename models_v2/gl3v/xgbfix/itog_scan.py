"""Сканер исходника генератора: числа с дробной частью из двух и более знаков, целые из трёх и более цифр в строковых литералах — не допускаются.
Числа отчёта приходят из csv; идентификаторы с цифрами (`h22/`, `P1_TOCHKA.csv`) и годы не считаются."""
from __future__ import annotations

import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("itog_base", "itog_text", "itog_gates", "itog_head", "itog_s0", "itog_s2", "itog_s2b", "itog_s3", "itog_s3b", "itog_s4", "itog_s4b", "itog_s5",
         "itog_s6", "itog_s6b", "itog_s7", "itog_s7b", "itog_s9", "itog_build")
TOKEN = re.compile(r"(?<![\w.,])\d[\d ]*(?:[.,]\d+)?(?![\w])")
YEARS = range(2000, 2031)


def typed_numbers(text: str) -> list[str]:
    out = []
    for m in TOKEN.finditer(text):
        t = m.group(0).strip()
        digits = re.sub(r"\D", "", t.split(",")[0].split(".")[0])
        frac = re.search(r"[.,](\d+)$", t)
        if frac and len(frac.group(1)) >= 2:
            out.append(t)
        elif not frac and len(digits) >= 3 and not (len(digits) == 4 and int(digits) in YEARS):
            out.append(t)
    return out


def scan_source(src: str, name: str = "?") -> list[str]:
    tree = ast.parse(src)
    doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
           and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc:
            bad += [f"{name}:{n.lineno}: число «{t}» вписано в строку генератора" for t in typed_numbers(n.value)]
    return bad


def scan_all(directory: Path = HERE) -> list[str]:
    bad = []
    for f in FILES:
        p = directory / f"{f}.py"
        bad += scan_source(p.read_text(encoding="utf-8"), f"{f}.py") if p.exists() else [f"{f}.py: файла нет"]
    return bad


if __name__ == "__main__":
    probs = scan_all()
    print("\n".join(probs) if probs else "scan: ok")
    raise SystemExit(1 if probs else 0)
