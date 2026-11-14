"""AMD (Ж-269 п. 2; `docs/otchety/harj_struct/AMD_PLAN.md`, разд. 7.1): сторож чтения parquet — реальная RV t⁺ в синтетике К2 не читается.
Статус: DIAGNOSTIC. Реестр отбора и CHECKPOINT не затрагиваются.
Публичное API:
- `install()` заменяет `pandas.read_parquet` сторожем (идемпотентно): колонки по умолчанию — вся схема файла без `rv`; явный запрос `rv` — `SystemExit`; `READ_LOG` — журнал (путь, колонки);
- `uninstall()` возвращает прежнюю функцию (тесты); `leaked()` — записи журнала с колонкой rv (должно быть пусто); `reset()` очищает журнал.
Вызывается первой строкой (после `import torch`, класс № 152) каждого входа AMD. Нужен потому, что `r_loss.level_arrays` (через `r_walk.assemble`) читает `w5g.parquet` целиком, вместе с колонкой rv, значения которой не используются."""
from __future__ import annotations

import pandas as pd

RV = "rv"
READ_LOG: list = []
_orig = {"f": pd.read_parquet}


def _guarded(path, *args, columns=None, **kw):
    import pyarrow.parquet as pq
    if args:
        raise SystemExit("AMD: позиционные аргументы read_parquet не поддержаны сторожем")
    names = list(pq.read_schema(path).names)
    cols = [c for c in names if c != RV] if columns is None else list(columns)
    if RV in cols:
        raise SystemExit("AMD: запрошена колонка rv из %s — отказ (реальная RV t⁺ не читается)" % path)
    READ_LOG.append((str(path), tuple(cols)))
    return _orig["f"](path, columns=cols, **kw)


def install() -> None:
    if pd.read_parquet is not _guarded:
        _orig["f"] = pd.read_parquet
        pd.read_parquet = _guarded


def uninstall() -> None:
    if pd.read_parquet is _guarded:
        pd.read_parquet = _orig["f"]


def installed() -> bool:
    return pd.read_parquet is _guarded


def leaked() -> list:
    return [e for e in READ_LOG if RV in e[1]]


def reset() -> None:
    READ_LOG.clear()


if __name__ == "__main__":
    install()
    assert installed() and installed()
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "a.parquet"
        pd.DataFrame(dict(d=[1, 2], rv=[3.0, 4.0], v=[5.0, 6.0])).to_parquet(p)
        assert list(pd.read_parquet(p).columns) == ["d", "v"] and not leaked()
        try:
            pd.read_parquet(p, columns=["d", "rv"])
            raise AssertionError("rv не отклонён")
        except SystemExit:
            pass
    uninstall()
    assert not installed()
    print("amd_guard: ok")
