"""T1 цикл 3: регистрация до расчёта, расчёт только зарегистрированной пары, кэш с ключом (Д5), запись ряда и результата в реестр."""
from __future__ import annotations

import hashlib
import io

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c3 import c3_engine, c3_spec

CARD_SHA = "ea8fc9b6ddbc3f41e4dbfe7a86a847b412ad2c510ec0329393f56cf8c4665ece"  # shasum -a 256 docs/otchety/gl3v/T1/C3/C3_CARD.md (27.11.2026, до регистрации)
CYCLE = "3"
_DATA: list = []


def data_sha() -> str:
    if not _DATA:
        _DATA.append(c3_engine.data_sha())
    return _DATA[0]


def key_of(cfg: dict, h: int, scope: str) -> str:
    return hashlib.sha256("|".join([c3_engine.code_sha(), c3_engine.params_sha(cfg), data_sha(), str(h), scope]).encode()).hexdigest()


def is_registered(id: str, h: int) -> bool:
    return any(r["kind"] == "reg" and r["id"] == id and r.get("h") == str(h) and r["cycle"] == CYCLE and r["team"] == "T1" for r in reestr.read())


def register(id: str, cfg: dict, h: int, scope: str = "dev", role: str = "select") -> bool:
    """Строка реестра ДО расчёта. True — записана новая; False — пара уже была."""
    try:
        reestr.register(id, "T1", CYCLE, scope, c3_engine.code_sha(), c3_engine.params_sha(cfg), note=f"role={role};card={CARD_SHA[:8]}", h=h)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def register_dev() -> int:
    """Регистрация всех пар dev одной пачкой до первого расчёта (4 пары)."""
    return sum(register(c3_spec.PFX + s, c, h, "dev", r) for s, (c, r) in c3_spec.ITEMS.items() for h in c3_spec.H2)


def run(id: str, cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    """Расчёт (или кэш при совпадении ключа) → parquet → результат в реестр. Не зарегистрированная пара — отказ ДО расчёта, ничего не пишется."""
    if not is_registered(id, h):
        raise RuntimeError(f"пара ({id}, h={h}) не зарегистрирована: расчёт отказан до начала")
    path, kp, k = engine.OUT / f"{id}_h{h}.parquet", engine.OUT / f"{id}_h{h}.key", key_of(cfg, h, scope)
    if path.exists() and kp.exists() and kp.read_text() == k:
        return pd.read_parquet(path)
    fr = c3_engine.forecast(cfg, h, scope)
    if path.exists():  # ключ устарел: ряд принимается, только если новый расчёт даёт его побайтно (как c2_runner)
        old, buf = pd.read_parquet(path), io.BytesIO()
        fr.to_parquet(buf)
        if not pd.read_parquet(buf).equals(old):
            raise RuntimeError(f"{path.name}: ряд записан другим кодом и не воспроизводится — прежние ряды не перезаписываются")
        kp.write_text(k)
        return old
    fr.to_parquet(path)
    kp.write_text(k)
    try:
        reestr.record(id, float(evalq.d1(evalq.align({"x": engine.for_eval(fr)}), ["x"]).iloc[0]), h=h)
    except reestr.RegistryError:
        pass
    return fr
