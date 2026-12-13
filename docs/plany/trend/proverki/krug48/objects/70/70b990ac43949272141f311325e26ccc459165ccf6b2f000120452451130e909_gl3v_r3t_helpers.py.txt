"""Помощники листа Р3-TST3: мутанты — копии модулей в scratchpad (боевые файлы не правятся)."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUT_DIR = Path(os.environ.get(
    "GL3V_R3T3_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3T3"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def mutant(rel: str, tag: str, old: str, new: str):
    """Копия `rel` с заменой old→new, загруженная как модуль; якорь обязан существовать (иначе тест красный: якорь устарел)."""
    src = ROOT / rel
    text = src.read_text(encoding="utf-8")
    assert old in text, f"якорь мутанта {tag} устарел в {rel}"
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    p = MUT_DIR / f"{src.stem}__{tag}.py"
    p.write_text(text.replace(old, new), encoding="utf-8")
    pkg = ".".join(Path(rel).with_suffix("").parts[:-1])  # относительные импорты мутанта идут в пакет оригинала
    importlib.import_module(pkg)
    spec = importlib.util.spec_from_file_location(f"{pkg}.r3t3_{src.stem}_{tag}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
