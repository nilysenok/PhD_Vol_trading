"""Р3-TST4: общие помощники (в самом файле тестов нет). Мутанты — копии модулей в scratchpad листа; боевой код не правится."""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUT_DIR = Path(os.environ.get(
    "GL3V_R4T_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3TG"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def mutant(rel: str, tag: str, *repl: tuple):
    """Копия `rel` с подменами (old, new); каждое old обязано встретиться ровно один раз (иначе якорь устарел — красный)."""
    src = ROOT / rel
    text = src.read_text(encoding="utf-8")
    for old, new in repl:
        assert text.count(old) == 1, f"якорь мутанта {tag} в {rel}: {text.count(old)} вхождений: {old!r}"
        text = text.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    p = MUT_DIR / f"{src.stem}__{safe}.py"
    p.write_text(text, encoding="utf-8")
    pkg = ".".join(Path(rel).with_suffix("").parts[:-1])
    importlib.import_module(pkg)
    name = f"{pkg}.r4t_{src.stem}_{safe}"
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m
