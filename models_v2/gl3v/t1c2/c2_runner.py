"""T1 цикл 2: регистрация до расчёта, расчёт, кэш с ключом (Д5), запись ряда и результата в реестр (цикл '2')."""
from __future__ import annotations

import functools
import hashlib
import io

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine, c2_spec

CARD_SHA = "6eb2ca5e2a01538ac75e20b5b6c0fe9a2d741055f599dc954a662b5d353dc66a"  # shasum -a 256 docs/otchety/gl3v/T1/C2_CARD.md (26.11.2026, до регистрации)
H3 = (1, 5, 22)
CYCLE = "2"


@functools.lru_cache(maxsize=1)
def _data_sha() -> str:
    return c2_engine.data_sha()


def key_of(cfg: dict, h: int, scope: str) -> str:
    return hashlib.sha256("|".join([c2_engine.code_sha(), c2_engine.params_sha(cfg), _data_sha(), str(h), scope]).encode()).hexdigest()


def register(id: str, cfg: dict, h: int, scope: str = "dev", role: str = "select") -> bool:
    """Строка реестра ДО расчёта. True — записана новая; False — пара уже была (повтор прогона, строки нет)."""
    try:
        reestr.register(id, "T1", CYCLE, scope, c2_engine.code_sha(), c2_engine.params_sha(cfg),
                        note=f"role={role};card={CARD_SHA[:8]}", h=h)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def register_all(items: dict, scope: str = "dev") -> int:
    """items: {полный id: (cfg, role)}; все три горизонта. Возвращает число новых строк."""
    return sum(register(i, c, h, scope, r) for i, (c, r) in items.items() for h in H3)


def run(id: str, cfg: dict, h: int, scope: str = "dev", role: str = "select") -> pd.DataFrame:
    """Регистрация (если нет) → расчёт (или кэш при совпадении ключа) → parquet → результат в реестр."""
    register(id, cfg, h, scope, role)
    path, kp = engine.OUT / f"{id}_h{h}.parquet", engine.OUT / f"{id}_h{h}.key"
    k = key_of(cfg, h, scope)
    if path.exists() and kp.exists() and kp.read_text() == k:
        return pd.read_parquet(path)
    fr = c2_engine.forecast(cfg, h, scope)
    if path.exists():  # ключ устарел (код или данные другие): ряд принимается, только если новый расчёт даёт его побайтно; иначе — новый id
        old, buf = pd.read_parquet(path), io.BytesIO()
        fr.to_parquet(buf)
        if not pd.read_parquet(buf).equals(old):
            raise RuntimeError(f"{path.name}: ряд записан другим кодом и не воспроизводится — прежние ряды не перезаписываются (новый id)")
        kp.write_text(k)  # воспроизведён побайтно под новым ключом: ряд не тронут, ключ обновлён (как t1/runner.py)
        return old
    fr.to_parquet(path)
    kp.write_text(k)
    try:
        reestr.record(id, d1_of(fr), h=h)
    except reestr.RegistryError:
        pass
    return fr


def d1_of(fr: pd.DataFrame, name: str = "x") -> float:
    return float(evalq.d1(evalq.align({name: engine.for_eval(fr)}), [name]).iloc[0])


def ev(suffix: str, cfg: dict, h: int, role: str = "select") -> pd.DataFrame:
    """Ряд в формате evalq (date, ticker, rv, f) по суффиксу id."""
    return engine.for_eval(run(c2_spec.PFX + suffix, cfg, h, "dev", role))
