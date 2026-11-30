"""Р7-T12: общее для мутантов-пробелов C12 (VERIFY_C12 разд. 3: M9b, M11c, M15c, M16a, M16b). Мутант строится из ИСХОДНОГО ТЕКСТА боевой функции с одной заменой и подставляется
в память (`monkeypatch`); код `models_v2/` не правится, на диск ничего не пишется. Замена обязана попасть ровно в одно место — иначе якорь устарел, а тест не доказывает ничего (№ 192)."""
from __future__ import annotations

import inspect
import os
import textwrap
import types
from pathlib import Path


def mutant(fn, old: str, new: str):
    """Копия функции `fn` с заменой `old` → `new` в тексте (глобалы — настоящего модуля, подмены `monkeypatch` в них видны)."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, f"{fn.__name__}: якорь мутанта «{old}» найден {src.count(old)} раз (нужно ровно 1): код изменился — обновить мутанта"
    mod = compile(src.replace(old, new), f"<mutant {fn.__name__}>", "exec")
    code = next(c for c in mod.co_consts if isinstance(c, types.CodeType) and c.co_name == fn.__name__)
    out = types.FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    out.__kwdefaults__ = fn.__kwdefaults__
    return out


def age(paths, ns: int = 10**18) -> dict:
    """Состарить файлы (mtime = 1 января 2001, ns), вернуть их снимок (mtime_ns, inode, size, байты): любая перезапись, даже тем же содержимым, меняет mtime."""
    out = {}
    for p in map(Path, paths):
        os.utime(p, ns=(ns, ns))
        out[str(p)] = stamp(p)
    return out


def stamp(p) -> tuple:
    st = Path(p).stat()
    return (st.st_mtime_ns, st.st_ino, st.st_size, Path(p).read_bytes())
