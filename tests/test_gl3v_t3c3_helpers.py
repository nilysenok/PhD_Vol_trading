"""Р2-TST: помощники тестов T3c3 (LightGBM, цикл 3, h = 22). Тестов здесь нет: файл подключается из `test_gl3v_t3c3_*.py`.

Мутанты — копии модулей `models_v2/gl3v/t3c3/*.py` в scratchpad (боевой код не меняется); реальные ряды и реестр только читаются.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T3C3 = ROOT / "models_v2/gl3v/t3c3"
MUT_DIR = Path(os.environ.get(
    "GL3V_T3C3T_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R2T/t3c3"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def real(name: str):
    return importlib.import_module(f"models_v2.gl3v.t3c3.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str = "m", bind: dict | None = None):
    """Копия модуля t3c3.<name> с подменами (old, new); каждое old обязано встретиться ровно один раз. bind — {атрибут: объект} после загрузки."""
    src = (T3C3 / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gl3v_t3c3_mut_{name}_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for k, v in (bind or {}).items():
        setattr(mod, k, v)
    return mod


def caught(check, *args, **kw) -> bool:
    """True, если проверка упала на AssertionError (мутант пойман)."""
    try:
        check(*args, **kw)
    except AssertionError:
        return True
    return False
