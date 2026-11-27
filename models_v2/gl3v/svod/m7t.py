"""Тесты не-автора и заморозка GJR/LSTM/GRU в сводке (Р3-L-SV, толкование (28)): статус тестов — из TEST_M7T.md, не из текста в коде.

Статус завершения «зафиксирован (<манифест>, коммит …)» — только при трёх условиях: манифест есть; `m7z.<gjr|nn>_close --check` зелёный;
независимая проверка «воспроизведено» (в том числе «с замечаниями»). Иначе — прежний статус.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

TEST_FILE = "docs/otchety/gl3v/TEST_M7T.md"
M7 = "docs/otchety/gl3v/M7"
FREEZE = {"GJR-GARCH": ("GJR_FREEZE_R3", "gjr_close"), "LSTM": ("NN_FREEZE_R3", "nn_close"), "GRU": ("NN_FREEZE_R3", "nn_close")}
VERIFIED = "воспроизведено"
NO_TESTS = "тестов не-автора нет (нет TEST_M7T.md)"


def run_check(root: Path, mod: str) -> bool:
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"models_v2.gl3v.m7z.{mod}", "--check"], cwd=root, capture_output=True, text=True)
    return r.returncode == 0


def defects(text: str) -> list:
    """Нумерованные пункты раздела «Дефекты»: текст до слова «Влияние»."""
    sec = text.partition("## Дефекты")[2]
    return [re.sub(r"\s+", " ", m.group(1).split(" Влияние")[0]).strip() for m in re.finditer(r"^\d+\.\s+(.+)$", sec, re.M)]


def read(root: Path, check: Callable = run_check) -> tuple[dict, list]:
    """{"defects": список|None, "freeze": {манифест: коммит|None}, "ok": {манифест: зелёный ли --check}}; файлы-входы."""
    files, out = [], {"defects": None, "freeze": {}, "ok": {}}
    p = root / TEST_FILE
    if p.is_file():
        files.append(p)
        out["defects"] = defects(p.read_text(encoding="utf-8"))
    for name, mod in sorted(set(FREEZE.values())):
        f = root / M7 / f"{name}.json"
        commit = None
        if f.is_file():
            files.append(f)
            try:
                commit = str(json.loads(f.read_text(encoding="utf-8")).get("commit", "")) or None
            except ValueError:
                commit = None
        out["freeze"][name] = commit
        out["ok"][name] = bool(commit) and check(root, mod)
    return out, files


def note(src: dict | None) -> str:
    d = (src or {}).get("defects")
    if d is None:
        return NO_TESTS
    lst = "; ".join(f"({i}) {x}" for i, x in enumerate(d, 1)) if d else "дефектов нет"
    return f"тесты не-автора: TEST_M7T.md, дефекты: {lst}"


def shown(m: str, verdict: str, src: dict | None) -> str:
    """Статус завершения или пусто (тогда остаётся прежний статус)."""
    if m not in FREEZE or not src:
        return ""
    name = FREEZE[m][0]
    commit = src["freeze"].get(name)
    if commit and src["ok"].get(name) and VERIFIED in verdict:
        return f"зафиксирован ({name}, коммит {commit[:8]})"
    return ""


def apply(ov, m: str, status_check: str, src: dict | None):
    """Дополняет подмену строки (или создаёт её): дописка к проверке и статус завершения."""
    from .frz import Ov
    if m not in FREEZE:
        return ov
    ov = ov or Ov()
    return ov._replace(shown=shown(m, status_check, src) or ov.shown, note="; ".join(x for x in (ov.note, note(src)) if x))
