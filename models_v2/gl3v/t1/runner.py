"""T1: регистрация до расчёта, расчёт, кэш с ключом (Д5), запись ряда и результата в реестр."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1 import engine

CARD_SHA = "68471010998b5b15a9eb90f47687959360aa2a4880acc4d0452aaeaf7f55c281"
H3 = (1, 5, 22)


def key_of(cfg: dict, h: int, scope: str) -> str:
    import hashlib
    return hashlib.sha256("|".join([engine.code_sha(), engine.params_sha(cfg), engine.data_sha(), str(h), scope]).encode()).hexdigest()


def register(id: str, cfg: dict, h: int, scope: str = "dev", role: str = "select") -> None:
    """Строка реестра ДО расчёта; повтор той же пары — не ошибка (прогон повторяется), но новой строки нет."""
    try:
        reestr.register(id, "T1", "1", scope, engine.code_sha(), engine.params_sha(cfg),
                        note=f"role={role};card={CARD_SHA[:8]}", h=h)
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise


def d1_of(fr: pd.DataFrame, name: str = "x") -> float:
    L = evalq.align({name: engine.for_eval(fr)})
    return float(evalq.d1(L, [name]).iloc[0])


def run(id: str, cfg: dict, h: int, scope: str = "dev", role: str = "select") -> pd.DataFrame:
    """Регистрация → расчёт (или кэш при совпадении ключа) → parquet → результат в реестр."""
    register(id, cfg, h, scope, role)
    path, kp = engine.OUT / f"{id}_h{h}.parquet", engine.OUT / f"{id}_h{h}.key"
    k = key_of(cfg, h, scope)
    if path.exists() and kp.exists() and kp.read_text() == k:
        return pd.read_parquet(path)
    fr = engine.forecast(cfg, h, scope)
    if path.exists():  # ключ устарел (код или данные другие): закрытый ряд не перезаписывается — принимается, только если новый расчёт его воспроизводит
        old, buf = pd.read_parquet(path), io.BytesIO()
        fr.to_parquet(buf)
        if not pd.read_parquet(buf).equals(old):
            raise RuntimeError(f"{path.name}: ряд записан другим кодом и не воспроизводится — прежние ряды не перезаписываются (новый id)")
        kp.write_text(k)  # воспроизведён побайтно под новым ключом: ряд не тронут, ключ обновлён (следующий запуск — из кэша)
        return old
    fr.to_parquet(path)
    kp.write_text(k)
    try:
        reestr.record(id, d1_of(fr), h=h)
    except reestr.RegistryError:
        pass
    return fr


def run3(id: str, cfg: dict, scope: str = "dev", role: str = "select") -> dict:
    return {h: run(id, cfg, h, scope, role) for h in H3}
