"""AMD-T1, тестировщик: общее для тестов мира и прохода (AMD_PLAN разд. 3, 7.1, 8; GATES_AMD_T1).
- `mod(short)` — модуль `models_v2.s18.amd_<short>`: боевой или копия-мутант из AMD_MUT_DIR (файл `amd_<short>.py` в каталоге; прочие модули — боевые);
- `spy_on()/spy_off()` — запись чтения parquet на уровне pyarrow (`READS`); чтение без явных колонок или с колонкой rv — AssertionError ДО чтения (реальная RV t⁺ тестами не читается);
- `forbidden_refs(src)` — AST-сканер запрещённых вызовов (М1в); `Y_FILE_COLUMNS` — колонки, которые не должны попасть в чтение.
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145). Сторож `amd_guard` ставится при импорте `amd_world` — `restore_pandas()` возвращает pandas.read_parquet."""
import ast
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MUT = os.environ.get("AMD_MUT_DIR")
ORDER = ("amd_guard", "amd_world", "amd_walk")
PKG = "models_v2.s18"
READS: list = []
_cache: dict = {}
_state: dict = {}
SEED = (20261113, 268)
N = 2198
FORBIDDEN = {("am_walk", "ctx"), ("am_walk", "inputs"), ("x1_w3_core", "load"), ("cm_layers", "inputs")}


def mod(short: str):
    """Боевой модуль или мутант; зависимости загружаются в порядке ORDER (мутант guard виден world через атрибут пакета)."""
    import torch  # noqa: F401  (первым, класс № 152)
    full = "amd_" + short
    pkg = importlib.import_module(PKG)
    for n in ORDER[: ORDER.index(full) + 1]:
        if n in _cache:
            continue
        p = Path(MUT) / (n + ".py") if MUT else None
        if p is not None and p.exists():
            sys.modules.pop(PKG + "." + n, None)
            spec = importlib.util.spec_from_file_location(PKG + "." + n, p)
            m = importlib.util.module_from_spec(spec)
            sys.modules[PKG + "." + n] = m
            setattr(pkg, n, m)
            spec.loader.exec_module(m)
        else:
            m = importlib.import_module(PKG + "." + n)
        _cache[n] = m
    return _cache[full]


def spy_on() -> None:
    import pyarrow.parquet as pq
    if "real" in _state:
        return
    _state["real"] = pq.read_table

    def spy(*a, **k):
        src = str(a[0] if a else k.get("source"))
        cols = k.get("columns")
        READS.append((src, None if cols is None else tuple(cols)))
        if cols is None or "rv" in cols:
            raise AssertionError("AMD-тест: чтение parquet без явных колонок или с rv: %s %s" % (src, cols))
        return _state["real"](*a, **k)

    pq.read_table = spy


def spy_off() -> None:
    import pyarrow.parquet as pq
    if "real" in _state:
        pq.read_table = _state.pop("real")


def restore_pandas(orig) -> None:
    pd.read_parquet = orig
    g = _cache.get("amd_guard")
    if g is not None:
        g.uninstall()
        pd.read_parquet = orig


def _aliases(tree) -> dict:
    al = {}
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            for a in nd.names:
                al[(a.asname or a.name.split(".")[0])] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(nd, ast.ImportFrom):
            for a in nd.names:
                al[a.asname or a.name] = (nd.module or "") + "." + a.name
    return al


def _dotted(nd):
    parts = []
    while isinstance(nd, ast.Attribute):
        parts.append(nd.attr)
        nd = nd.value
    if isinstance(nd, ast.Name):
        return [nd.id] + parts[::-1]
    return None


def forbidden_refs(src: str) -> list:
    """Запрещённые обращения (М1в): am_walk.ctx/inputs, x1_w3_core.load, cm_layers.inputs — через `from … import`, псевдоним модуля или полный путь."""
    tree, al, bad = ast.parse(src), None, []
    al = _aliases(tree)
    for nd in ast.walk(tree):
        if isinstance(nd, ast.ImportFrom):
            mod_last = (nd.module or "").split(".")[-1]
            for a in nd.names:
                if (mod_last, a.name) in FORBIDDEN:
                    bad.append("%s.%s" % (mod_last, a.name))
        if isinstance(nd, ast.Attribute):
            d = _dotted(nd)
            if not d or len(d) < 2:
                continue
            full = al.get(d[0], d[0]).split(".") + d[1:]
            for i in range(1, len(full)):
                if (full[i - 1], full[i]) in FORBIDDEN:
                    bad.append("%s.%s" % (full[i - 1], full[i]))
    return sorted(set(bad))


def amd_sources() -> dict:
    """Файлы amd_*.py: боевые, но с заменой на копию-мутант из AMD_MUT_DIR при совпадении имени."""
    out = {p.name: p for p in (ROOT / "models_v2/s18").glob("amd_*.py")}
    if MUT:
        out.update({p.name: p for p in Path(MUT).glob("amd_*.py")})
    return out
