"""T3-F: ключ кэша рядов (Д5) и отказ перезаписи. Чистые функции: реестр передаётся строками, файлов рядов модуль не пишет.

Ряд берётся с диска, только если строка `reg` реестра (id, h) несёт тот же params_sha (спецификация, HP json, seeds, хэш данных) и тот же
code_sha, что вычислены сейчас. Исключение — ряды, зарегистрированные до исправления (ключ без хэша данных): они принимаются, если ключ
сходится с прежней формулой, code_sha входит в `LEGACY_CODE.json` (проверено побитным пересчётом, см. отчёт) и спецификация в JSON ряда
совпадает с ожидаемой. Иначе — отказ: новая спецификация или код требуют нового id.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from models_v2.gl3v.common import data

LEGACY_FILE = Path(__file__).resolve().parents[3] / "docs/otchety/gl3v/T3/C1/LEGACY_CODE.json"
_SHA: dict = {}


class CacheKeyError(RuntimeError):
    """Файл ряда есть, а ключ (спецификация, код, данные) не совпал или регистрации нет."""


def file_sha(path) -> str:
    """sha256 файла; в процессе — кэш по (путь, mtime, размер). Нет файла — «absent»."""
    p = Path(path)
    if not p.exists():
        return "absent"
    st = p.stat()
    k = (str(p), st.st_mtime_ns, st.st_size)
    if k not in _SHA:
        _SHA[k] = hashlib.sha256(p.read_bytes()).hexdigest()
    return _SHA[k]


def data_sha() -> str:
    """Хэш входных данных обучения: features_all.parquet (цели и 234 признака) и features_pit_v3.parquet (PIT-признаки)."""
    return hashlib.sha256(f"{file_sha(data.FEATURES_DISS)}|{file_sha(data.FEATURES_PIT_V3)}".encode()).hexdigest()


def refuse_overwrite(*paths) -> None:
    """FileExistsError, если хоть один файл ряда уже есть (ряд другой спецификацией не перезаписывается)."""
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        raise FileExistsError(f"ряд уже записан, перезапись отказана (новая спецификация — новый id): {ex}")


def v1(spec: dict, h: int, seeds, params: dict) -> str:
    """Прежний ключ реестра (до исправления Д5): без хэша данных."""
    return hashlib.sha256(json.dumps([spec, h, list(seeds), params], sort_keys=True, default=str).encode()).hexdigest()


def legacy_keys(spec: dict, kind, h: int, seeds, params: dict) -> list:
    return [v1({**spec, "_k": kind}, h, seeds, params), v1(spec, h, seeds, params)]


def legacy_codes(path: Path = LEGACY_FILE) -> set:
    return set(json.loads(Path(path).read_text())["code_sha"]) if Path(path).exists() else set()


def json_matches(out: Path, cfg: str, h: int, seeds, spec: dict, kind) -> bool:
    """Спецификация и поправка K в JSON каждого seed ряда совпадают с ожидаемыми."""
    norm = lambda x: json.dumps(json.loads(json.dumps(x, default=float)), sort_keys=True)  # noqa: E731
    for s in seeds:
        p = Path(out) / f"{cfg}.h{h}.s{s}.json"
        if not p.exists():
            return False
        m = json.loads(p.read_text())
        if norm(m.get("spec")) != norm(spec) or m.get("k") != kind:
            return False
    return True


def check_cached(rows: list, cfg: str, h: int, key: str, code: str, legacy=(), json_ok: bool = True) -> str:
    """'key' — ключ совпал; 'legacy' — принят по прежнему ключу; иначе CacheKeyError."""
    reg = [r for r in rows if r["kind"] == "reg" and r["id"] == cfg and r["h"] == str(h)]
    if not reg:
        raise CacheKeyError(f"{cfg} h={h}: файл ряда есть, регистрации нет")
    r = reg[0]
    if r["params_sha"] == key and r["code_sha"] == code:
        return "key"
    if r["params_sha"] in legacy and r["code_sha"] in legacy_codes() and json_ok:
        return "legacy"
    raise CacheKeyError(f"{cfg} h={h}: ключ кэша не совпал (спецификация, HP, данные или код изменены) — считать новым id; reg code {r['code_sha'][:8]}, сейчас {code[:8]}")
