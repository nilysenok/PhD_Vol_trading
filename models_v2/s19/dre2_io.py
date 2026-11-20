"""E2 / К3 (`SPEC_E2_E4.md` разд. 3): запись «только один раз», дозапись, снимок для `--check`. Сети нет, цен не читает.

- `Refusal` — отказ до записи; наследует SystemExit (отказ не глотается `except Exception`).
- `write_once(path, obj)`: тот же sha — no-op, иное содержимое — отказ; запись атомарная (tmp → link: «создать, только если нет», № 49, № 174).
- `append_line(path, row, unique_key=None, prefix_sha=None)`: только дописывание одной строки JSON; прежние байты не меняются.
- `append_rows(path, df, key=None)`: parquet переписывается атомарно; прежние строки — побитный префикс; тот же ключ иным содержимым — отказ.
- `snapshot(paths)` / `diff_snapshots(a, b)`: сверка `--check` снимком sha, а не отсутствием файлов (№ 204 г).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


class Refusal(SystemExit):
    """Отказ до записи: ничего на диск не пишется."""


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rel(path) -> str:
    """Ключ пути в снимках: от корня проекта, если путь внутри него; иначе абсолютный."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def to_bytes(obj) -> bytes:
    if isinstance(obj, bytes):
        return obj
    if isinstance(obj, str):
        return obj.encode("utf-8")
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def _put_atomic(path: Path, data: bytes, replace: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(path)
    fd = os.open(t, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        if replace:
            os.replace(t, path)
        else:
            os.link(t, path)  # атомарно «создать, если нет»
    finally:
        if t.exists():
            t.unlink()


def write_once(path, obj) -> str:
    """'written' | 'noop'; иное содержимое при существующем файле — Refusal (до любой записи)."""
    path, data = Path(path), to_bytes(obj)
    for _ in range(2):
        if path.exists():
            if sha_file(path) == sha_bytes(data):
                return "noop"
            raise Refusal(f"write_once: файл есть, содержимое иное, перезапись запрещена: {rel(path)}")
        try:
            _put_atomic(path, data, replace=False)
            return "written"
        except FileExistsError:
            continue  # гонка: файл появился между проверкой и link — сверим заново
    raise Refusal(f"write_once: не удалось создать {rel(path)}")


def _lines_ok(raw: bytes, path) -> list:
    if raw and not raw.endswith(b"\n"):
        raise Refusal(f"append_line: {rel(path)} оборван (нет перевода строки в конце)")
    try:
        return [json.loads(x) for x in raw.decode("utf-8").splitlines()]
    except ValueError as e:
        raise Refusal(f"append_line: {rel(path)} нечитаем: {e}") from None


def append_line(path, row: dict, unique_key: str = None, prefix_sha: str = None) -> str:
    """'appended' | 'noop'. Прежние байты не трогаются; проверка: префикс не изменился (sha) и после записи файл = старое + строка."""
    path = Path(path)
    line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with open(path, "rb") as f:
            old = f.read()
        rows = _lines_ok(old, path)
        if prefix_sha is not None and sha_bytes(old) != prefix_sha:
            raise Refusal(f"append_line: прежнее содержимое {rel(path)} изменилось (sha не совпал)")
        if unique_key is not None:
            same = [r for r in rows if r.get(unique_key) == row.get(unique_key)]
            if same:
                if all(json.dumps(r, ensure_ascii=False, sort_keys=True) == json.dumps(row, ensure_ascii=False, sort_keys=True) for r in same):
                    return "noop"
                raise Refusal(f"append_line: {unique_key}={row.get(unique_key)!r} уже записан иным содержимым")
        os.write(fd, line)
        os.fsync(fd)
        with open(path, "rb") as f:
            new = f.read()
        if new != old + line:
            raise Refusal(f"append_line: {rel(path)} после записи не равен «старое + строка» (параллельная запись?)")
        return "appended"
    finally:
        os.close(fd)


def _col_equal(a: pd.Series, b: pd.Series) -> bool:
    if a.dtype.kind == "f":  # побитно, NaN с любой полезной нагрузкой — один NaN
        x, y = a.to_numpy(), b.to_numpy()
        nan = np.array(np.nan, dtype=x.dtype)
        x, y = np.where(np.isnan(x), nan, x), np.where(np.isnan(y), nan, y)
        return x.tobytes() == y.tobytes()
    return bool(a.reset_index(drop=True).equals(b.reset_index(drop=True)))


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Побитное равенство: те же колонки, dtype, значения (индекс не сравнивается)."""
    if list(a.columns) != list(b.columns) or list(a.dtypes) != list(b.dtypes) or len(a) != len(b):
        return False
    return all(_col_equal(a[c], b[c]) for c in a.columns)


def append_rows(path, df: pd.DataFrame, key=None) -> str:
    """'written' | 'appended' | 'noop'. key — имя или список колонок ключа строки.
    Прежние строки — побитный префикс; строка уже записанного ключа: то же содержимое — пропуск, иное — Refusal."""
    path, df = Path(path), df.reset_index(drop=True)
    keys = [key] if isinstance(key, str) else list(key or [])
    if keys and df.duplicated(keys).any():
        raise Refusal(f"append_rows: дубль ключа {keys} внутри добавляемых строк")
    if not path.exists():
        _put_parquet(path, df)
        return "written"
    old = pd.read_parquet(path)
    if list(old.columns) != list(df.columns) or list(old.dtypes) != list(df.dtypes):
        raise Refusal(f"append_rows: схема {rel(path)} изменилась: {dict(old.dtypes.astype(str))} против {dict(df.dtypes.astype(str))}")
    if keys:
        pos = {tuple(r): i for i, r in enumerate(old[keys].itertuples(index=False, name=None))}
        take = []
        for j, r in enumerate(df[keys].itertuples(index=False, name=None)):
            if tuple(r) not in pos:
                take.append(j)
            elif not frames_equal(old.iloc[[pos[tuple(r)]]], df.iloc[[j]]):
                raise Refusal(f"append_rows: ключ {dict(zip(keys, r))} уже записан иным содержимым")
        df = df.iloc[take].reset_index(drop=True)
    if df.empty:
        return "noop"
    out = pd.concat([old, df], ignore_index=True)
    _put_parquet(path, out)
    back = pd.read_parquet(path)
    if not frames_equal(back.iloc[: len(old)], old):
        raise Refusal(f"append_rows: после записи прежние строки {rel(path)} не побитный префикс")
    return "appended"


def _put_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(path)
    try:
        df.to_parquet(t, index=False)
        os.replace(t, path)
    finally:
        if t.exists():
            t.unlink()


def snapshot(paths) -> dict:
    """{путь: sha256} по файлам и рекурсивно по каталогам (включая скрытые и tmp: утёкший временный файл виден). Нет пути — нет записи."""
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            out[rel(p)] = sha_file(p)
        elif p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file():
                    out[rel(q)] = sha_file(q)
    return out


def diff_snapshots(a: dict, b: dict) -> list:
    """Пусто — снимки равны; иначе перечень: добавлен / удалён / изменён."""
    d = [f"добавлен {k}" for k in sorted(b.keys() - a.keys())] + [f"удалён {k}" for k in sorted(a.keys() - b.keys())]
    return d + [f"изменён {k}" for k in sorted(a.keys() & b.keys()) if a[k] != b[k]]
