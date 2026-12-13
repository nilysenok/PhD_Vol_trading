"""AC-OR-T, тестировщик: общее для `tests/test_s18_ac_or*.py` (S_AC_SPEC разд. 5.3, 5.4, 5.6, 9; S_AC_SPEC_ADD разд. 1–2; GATES_AC O.G1/O.G2, GATES A.G1).
- `real()` — боевые `ac_or`, `ac_or_chk`, `ac_or_x` (первым torch, № 152); после каждого теста сторож parquet снимается (`restore`, класс № 43/52/110/185);
- `iso_mutant(edits, tmp)` — копия `ac_or.py` с точечными заменами (число вхождений проверяется) + нетронутая копия `ac_or_x.py` в tmp; возвращает модуль-копию `ac_or_x`,
  чей `check_iso` читает файлы своего каталога (мутант AC-M25 ловится именно им);
- `snapshot()` — sha всех выходов листа: CSV, CHECKPOINT, реестр, кэш `AC/`.
Ничего не пишется в data/, docs/, реестр, CHECKPOINT. Проверочный набор не вызывается."""
import hashlib
import importlib
import importlib.util
import sys
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
ORIG_READ = pd.read_parquet
CSV = ROOT / "docs/otchety/harj_struct/S_AC_OR.csv"
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
TRIALS = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"
CACHE = ROOT / "data/regen/harj_struct/AC"
ROLES = ("mem", "int", "rob")


def real():
    import torch  # noqa: F401  (первым, класс № 152)
    O = importlib.import_module(PKG + ".ac_or")
    K = importlib.import_module(PKG + ".ac_or_chk")
    X = importlib.import_module(PKG + ".ac_or_x")
    return O, K, X


def restore() -> None:
    g = sys.modules.get(PKG + ".amd_guard")
    if g is not None:
        g.uninstall()
    pd.read_parquet = ORIG_READ


def edited(src: str, edits) -> str:
    for old, new, cnt in edits:
        if src.count(old) != cnt:
            raise AssertionError("мутант: %r найдено %d раз, ожидалось %d" % (old, src.count(old), cnt))
        src = src.replace(old, new)
    return src


def iso_mutant(edits, tmp):
    """tmp/ac_or.py = ac_or.py с правками; tmp/ac_or_x.py = боевой. Модуль-копия ac_or_x загружается под уникальным именем и не остаётся в sys.modules."""
    import torch  # noqa: F401
    base = ROOT / "models_v2/s18"
    Path(tmp, "ac_or.py").write_text(edited((base / "ac_or.py").read_text(encoding="utf-8"), edits), encoding="utf-8")
    Path(tmp, "ac_or_x.py").write_text((base / "ac_or_x.py").read_text(encoding="utf-8"), encoding="utf-8")
    name = "ac_or_x_mut_" + uuid.uuid4().hex[:8]
    spec = importlib.util.spec_from_file_location(name, Path(tmp) / "ac_or_x.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    finally:
        sys.modules.pop(name, None)
        restore()
    return m


def changed(a: dict, b: dict) -> list:
    """Имена файлов, чей sha изменился / появился / исчез между двумя снимками (для сообщения об ошибке)."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def snapshot() -> dict:
    """Выходы листа AC-OR: CSV, реестр, кэш `or_*` и миров сценариев mem/int/rob/weak (с k) и ключ `S.AC.OR` в CHECKPOINT.
    Параллельные листы (AC-TUNE пишет `null_*`, свои ключи CHECKPOINT) законно меняют остальное — их файлы и прочие ключи не наблюдаются; чужие ключи CHECKPOINT — через тест слияния."""
    import json
    mine = ("or_", "mem", "int", "rob", "weak")
    files = [CSV, TRIALS] + sorted(p for p in CACHE.rglob("*.npz") if p.name.startswith(mine))
    out = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    cp = json.loads(CKPT.read_text(encoding="utf-8")).get("S.AC.OR")
    out["CHECKPOINT:S.AC.OR"] = hashlib.sha256(json.dumps(cp, sort_keys=True).encode()).hexdigest()
    return out
