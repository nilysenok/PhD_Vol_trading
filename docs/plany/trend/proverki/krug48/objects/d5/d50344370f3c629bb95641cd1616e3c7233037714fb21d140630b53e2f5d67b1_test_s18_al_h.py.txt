"""AL-CORE-T, тестировщик: общее для тестов листа (S_AL_SPEC разд. 3, 8; GATES_AL C.G1–C.G4; GATES_AL_CORE_T).
- `real(short)` — боевой модуль `models_v2.s18.al_<short>` (первым torch, класс № 152);
- `mutant(short, edits, tmp, deps=())` — контекст: копия исходника с точечной заменой `(старое, новое, число вхождений)` подключена вместо боевого модуля; число вхождений проверяется
  (замена, не нашедшая своё место, — ошибка теста, а не «пойманный» мутант); состояние процесса (`sys.modules`, атрибуты пакета, сторож `pandas.read_parquet`) возвращается при выходе (класс № 185);
- `restore(orig)` — снять сторож `amd_guard` и вернуть `pandas.read_parquet`; `spy` — запись чтения parquet на уровне pyarrow.
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145); мутанты — в tmp_path."""
import contextlib
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
N = 2198
SEED_TUNE = (20261114, 270, 1)
SEED_VALID = (20261114, 270, 2)
ORIG_READ = pd.read_parquet
LAMS = (0.1, 0.01, 0.001)


def real(short: str):
    import torch  # noqa: F401  (первым, класс № 152)
    return importlib.import_module("%s.al_%s" % (PKG, short))


def mid() -> tuple:
    """Идентичность текущих модулей (боевых или мутантов): ключ кэшей тестов, чтобы мутант не читал кэш честного кода."""
    return id(real("world")), id(real("rule"))


def source(short: str) -> str:
    """Исходник ТЕКУЩЕГО модуля al_<short> (боевого или мутанта, подключённого `mutant`)."""
    return Path(real(short).__file__).read_text(encoding="utf-8")


def real_source(short: str) -> str:
    return (ROOT / "models_v2/s18" / ("al_%s.py" % short)).read_text(encoding="utf-8")


def edited(src: str, edits) -> str:
    for old, new, cnt in edits:
        if src.count(old) != cnt:
            raise AssertionError("мутант: %r найдено %d раз, ожидалось %d" % (old, src.count(old), cnt))
        src = src.replace(old, new)
    return src


@contextlib.contextmanager
def mutant(short: str, edits, tmp, deps=()):
    """Мутант модуля al_<short>; `deps` — другие al_*-модули, которые надо перезагрузить поверх мутанта (они импортируют его атрибутом пакета)."""
    import torch  # noqa: F401
    pkg = importlib.import_module(PKG)
    names = ["al_" + short] + ["al_" + d for d in deps]
    saved = {n: (sys.modules.get("%s.%s" % (PKG, n)), getattr(pkg, n, None)) for n in names}
    try:
        p = Path(tmp) / ("al_%s.py" % short)
        p.write_text(edited(real_source(short), edits), encoding="utf-8")
        for n in names:
            sys.modules.pop("%s.%s" % (PKG, n), None)
        for n in names:
            f = p if n == "al_" + short else ROOT / "models_v2/s18" / (n + ".py")
            spec = importlib.util.spec_from_file_location("%s.%s" % (PKG, n), f)
            m = importlib.util.module_from_spec(spec)
            sys.modules["%s.%s" % (PKG, n)] = m
            setattr(pkg, n, m)
            spec.loader.exec_module(m)
        yield sys.modules["%s.al_%s" % (PKG, short)]
    finally:
        for n, (m, a) in saved.items():
            sys.modules.pop("%s.%s" % (PKG, n), None)
            if m is not None:
                sys.modules["%s.%s" % (PKG, n)] = m
            if a is not None:
                setattr(pkg, n, a)
        restore(ORIG_READ)


def restore(orig=ORIG_READ) -> None:
    """Сторож `amd_guard` снят, `pandas.read_parquet` возвращён (порядок файлов al ↔ amd не важен)."""
    g = sys.modules.get(PKG + ".amd_guard")
    if g is not None:
        g.uninstall()
    pd.read_parquet = orig


def same(p, q) -> bool:
    """Словари результатов месяца: те же ключи, значения побитно (NaN = NaN)."""
    return p.keys() == q.keys() and all(np.array_equal(np.asarray(p[k], float), np.asarray(q[k], float), equal_nan=True) for k in p)


def g_of(a, b, c) -> dict:
    return {0.1: list(a), 0.01: list(b), 0.001: list(c)}
