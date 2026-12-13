"""Л21-Т (R15): статический сторож — переведённые модули не читают живой манифест `FIX_h*.json` мимо `fixrel` / снимка выпуска.

Сканер (AST): чтение живого — путь с `FIX_h` без `arhiv`, атрибуты `FIX` / `_live` / `take_snapshot` / `live_paths` / `FIX_DIR`; строки-выражения (docstring) и функция `fix_sha`
(хэш живого манифеста для выбора маршрута; не чтение содержимого) не считаются. Сканер сам проверен: чистые источники, синтетические мутанты и обратные правки настоящих файлов
(каждый переведённый модуль, откатанный к чтению живого, — ловится). Не переведённый `t4k1/inp.py` — `xfail(strict=True)` (шаг R15).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from models_v2.gl3v.common.data import ROOT

PKG = ROOT / "models_v2/gl3v"
LIVE_ATTRS = {"FIX", "_live", "take_snapshot", "live_paths", "FIX_DIR"}
LIVE_STR = re.compile(r"FIX/FIX_h|FIX_h\d|FIX_h$")
OK_FUNCS = {"fix_sha"}
CONVERTED = ["t4map/frames.py", "t4map/inputs.py", "t4map/run.py", "t4map/report.py", "t4map/tables.py", "t4map/regime.py", "t4map/doc.py","t4c6/rep_cmp.py", "t4c7/rep_cmp.py", "t4c8/rep_full.py", "t4k1u/rep.py"]
R15_REASON = "шаг R15, перерегистрация — `docs/otchety/gl3v/FIX/R14_TRIAGE/L21K_PLAN_R15.md`: `t4k1/inp.py` в `code_sha` пар K1, K1s, K1U, в Л21-К не правился"


def live_reads(src: str) -> list:
    """Места чтения живого манифеста в источнике (пусто — нет)."""
    out = []

    def walk(node, fn):
        for ch in ast.iter_child_nodes(node):
            f = ch.name if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if isinstance(ch, ast.Expr) and isinstance(ch.value, ast.Constant):
                continue
            if f not in OK_FUNCS:
                if isinstance(ch, ast.Attribute) and ch.attr in LIVE_ATTRS:
                    out.append(f"{ch.lineno}: .{ch.attr}")
                elif isinstance(ch, ast.Name) and ch.id in LIVE_ATTRS and isinstance(ch.ctx, ast.Load):
                    out.append(f"{ch.lineno}: {ch.id}")
                elif isinstance(ch, ast.Constant) and isinstance(ch.value, str) and LIVE_STR.search(ch.value) and "arhiv" not in ch.value:
                    out.append(f"{ch.lineno}: {ch.value[:40]!r}")
            walk(ch, f)

    walk(ast.parse(src), None)
    return out


def _src(rel: str) -> str:
    return (PKG / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize("rel", CONVERTED)
def test_converted_module_does_not_read_live_manifest(rel):
    assert live_reads(_src(rel)) == []


@pytest.mark.parametrize("src,n", [
    ('import json\nd = json.loads((root / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text())\n', 1),
    ('p = "docs/otchety/gl3v/FIX/FIX_h5.json"\n', 1),
    ("x = S.FIX / 'a'\n", 1),
    ("snap = S.take_snapshot()\n", 1),
    ("paths = FX.live_paths()\n", 1),
    ("v = S._live(5)\n", 1),
    ("def g():\n    return fix_sha()\n", 0),
    ('def fix_sha():\n    return S.FIX / f"FIX_h{h}.json"\n', 0),                     # хэш живого — разрешённая функция
    ('def other():\n    return S.FIX / f"FIX_h{h}.json"\n', 2),                       # та же строка в другой функции — нарушение
    ('"""Читает FIX_h5.json и S.FIX."""\nx = "docs/otchety/gl3v/FIX/arhiv/FIX_h5_ac7437be.json"\nt = f"FIX_h{{1,5,22}}.json в тексте"\n', 0),
])
def test_scanner_known_answers(src, n):
    assert len(live_reads(src)) == n, live_reads(src)


def _reverse(rel: str, old: str, new: str) -> str:
    s = _src(rel)
    assert old in s, f"{rel}: нет фрагмента для обратной правки {old!r}"
    return s.replace(old, new)


FX_LIVE = 'json.loads((root / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))'
REVERSE = [
    ("t4map/frames.py", 'fixrel.load(h, REV, RELEASE, COMMIT, root)', FX_LIVE),
    ("t4map/frames.py", 'fixrel.snapshot(REV, RELEASE, COMMIT, root)', "S.take_snapshot()"),
    ("t4map/inputs.py", '"docs/otchety/gl3v/FIX/arhiv/FIX_h5_ac7437be.json"', '"docs/otchety/gl3v/FIX/FIX_h5.json"'),
    ("t4map/inputs.py", '"docs/otchety/gl3v/FIX/arhiv/FIX_h22_ac7437be.json"', '"docs/otchety/gl3v/FIX/FIX_h22.json"'),
    ("t4c6/rep_cmp.py", "FX.snapshot_of(FX.resolve(rec))", "S.take_snapshot()"),
    ("t4c6/rep_cmp.py", "FX.resolve(rec)", "FX.live_paths()"),
    ("t4c7/rep_cmp.py", "FX.snapshot_of(FX.resolve(rec))", "S.take_snapshot()"),
    ("t4c7/rep_cmp.py", "FX.resolve(rec)", "FX.live_paths()"),
    ("t4c8/rep_full.py", "FX.snapshot_of(FX.resolve(rec))", "S.take_snapshot()"),
    ("t4c8/rep_full.py", "FX.resolve(rec)", "FX.live_paths()"),
    ("t4k1u/rep.py", "fixrel.snapshot(RG.FIX_REL, release=13)", "SR.take_snapshot()"),
]


@pytest.mark.parametrize("rel,old,new", REVERSE)
def test_scanner_catches_each_converted_module_reverted_to_live(rel, old, new):
    """Обратная правка настоящего файла (модуль снова читает живой) — сканер видит; честный файл — нет (тест выше)."""
    assert live_reads(_src(rel)) == [] and live_reads(_reverse(rel, old, new)) != []


# ------------------------------------------------ не переведённое: вызовы чтения манифеста вне снимка

MANIFEST_CALLS = {"base_frames", "base_version", "hybrid", "input_files", "find_version", "fix_versions", "hybrid_block", "exact_version", "most_accurate"}


def snapshotless_calls(src: str) -> list:
    """Вызовы функций, читающих манифест (`final_rows`, `series`, `tek_rows`, `ni_fix`), вне лексического `with …use_snapshot(...)`."""
    out = []

    def under_snapshot(item: ast.withitem) -> bool:
        e = item.context_expr
        return isinstance(e, ast.Call) and getattr(e.func, "attr", getattr(e.func, "id", "")) == "use_snapshot"

    def walk(node, inside):
        for ch in ast.iter_child_nodes(node):
            ins = inside or (isinstance(ch, ast.With) and any(under_snapshot(i) for i in ch.items))
            if isinstance(ch, ast.Call) and getattr(ch.func, "attr", "") in MANIFEST_CALLS and not inside:
                out.append(f"{ch.lineno}: {ch.func.attr}")
            walk(ch, ins)

    walk(ast.parse(src), False)
    return out


@pytest.mark.parametrize("src,n", [
    ("def f():\n    return FR.base_frames(1, 'm', 'dev', 'exact')\n", 1),
    ("def f():\n    with SR.use_snapshot(s):\n        return FR.base_frames(1, 'm', 'dev', 'exact')\n", 0),
    ("def f():\n    with fixrel.x(), SR.use_snapshot(s):\n        a = FR.base_frames(1)\n    return FR.hybrid(1, 'dev')\n", 1),
    ("def f():\n    with open('x'):\n        return S.find_version(5, 'a', 'KL1')\n", 1),
    ("def f():\n    return FR.compare({}, a, b, 1, 'full')\n", 0),
])
def test_snapshotless_scanner_known_answers(src, n):
    assert len(snapshotless_calls(src)) == n, snapshotless_calls(src)


def test_scan_property_is_satisfiable_by_plan_r15_step_a_model():
    """Модель правки плана п. 2а: строка 124 `inp.py` под `with SR.use_snapshot(fixrel.snapshot("9010324d", release=13)):` — сторож зелёный (xfail ниже станет зелёным)."""
    old = '    frames, bid = FR.base_frames(h, MODEL_NAMES[name], scope, "exact")'
    src = _src("t4k1/inp.py")
    assert old in src and snapshotless_calls(src) != []
    assert snapshotless_calls(src.replace(old, '    with SR.use_snapshot(fixrel.snapshot("9010324d", release=13)):\n        frames, bid = FR.base_frames(h, MODEL_NAMES[name], scope, "exact")')) == []


@pytest.mark.xfail(strict=True, reason=R15_REASON)
def test_k1_inp_calls_final_rows_only_under_snapshot():
    """`t4k1/inp.py`: чтение версий модели (`FR.base_frames` → манифест) — только под снимком выпуска; сейчас — вне снимка, живой манифест. `stat/final_rows.py` не правится:
    его вызовы закрытых этапов идут под `series.use_snapshot` у вызывающего (план п. 1)."""
    assert snapshotless_calls(_src("t4k1/inp.py")) == []
