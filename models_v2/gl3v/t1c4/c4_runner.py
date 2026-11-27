"""T1, цикл 4 и дополнения C3B_ADD1: регистрация до расчёта, расчёт только зарегистрированной пары, кэш с ключом (Д5), ряды и результат в реестр.
Один раннер на два цикла: `Cycle` задаёт имя цикла, карточку, модуль расчёта, префикс id, горизонты и число реализаций контроля."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1 import engine


@dataclass(frozen=True)
class Cycle:
    name: str  # значение поля cycle реестра
    card: Path
    eng: ModuleType  # code_sha(), params_sha(sfx, scope), data_sha(), forecast(sfx, scope, draw)
    pfx: str
    draws: Callable  # sfx -> список реализаций ([None] — одна)
    seed_note: str = ""


def card_sha(c: Cycle) -> str:
    if not c.card.exists():
        raise RuntimeError(f"нет карточки {c.card.name}: регистрация и расчёт отказаны")
    return hashlib.sha256(c.card.read_bytes()).hexdigest()


def key_of(c: Cycle, sfx: str, h: int, scope: str, draw: int | None) -> str:
    return hashlib.sha256("|".join([c.eng.code_sha(), c.eng.params_sha(sfx, scope), c.eng.data_sha(), str(h), scope, str(draw), card_sha(c)]).encode()).hexdigest()


def is_registered(c: Cycle, id: str, h: int) -> bool:
    return any(r["kind"] == "reg" and r["id"] == id and r.get("h") == str(h) and r["cycle"] == c.name and r["team"] == "T1" for r in reestr.read())


def register(c: Cycle, sfx: str, h: int, scope: str, role: str) -> bool:
    """Строка реестра ДО расчёта; True — записана новая, False — пара уже была."""
    note = f"role={role};card={card_sha(c)[:8]}" + (f";{c.seed_note}" if len(c.draws(sfx)) > 1 else "")
    try:
        reestr.register(c.pfx + sfx, "T1", c.name, scope, c.eng.code_sha(), c.eng.params_sha(sfx, scope), note=note, h=h)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def path_of(id: str, h: int, draw: int | None) -> tuple:
    stem = f"{id}_h{h}" if draw is None else f"{id}_d{draw:02d}_h{h}"
    return engine.OUT / f"{stem}.parquet", engine.OUT / f"{stem}.key"


def run_one(c: Cycle, sfx: str, h: int, scope: str, draw: int | None) -> pd.DataFrame:
    path, kp = path_of(c.pfx + sfx, h, draw)
    k = key_of(c, sfx, h, scope, draw)
    if path.exists() and kp.exists() and kp.read_text() == k:
        return pd.read_parquet(path)
    fr = c.eng.forecast(sfx, h, scope, draw)
    if path.exists():  # ключ устарел: ряд принимается, только если новый расчёт даёт его побайтно
        old, buf = pd.read_parquet(path), io.BytesIO()
        fr.to_parquet(buf)
        if not pd.read_parquet(buf).equals(old):
            raise RuntimeError(f"{path.name}: ряд записан другим кодом и не воспроизводится — прежние ряды не перезаписываются")
        kp.write_text(k)
        return old
    fr.to_parquet(path)
    kp.write_text(k)
    return fr


def run(c: Cycle, sfx: str, h: int, scope: str = "dev") -> list:
    """Расчёт (или кэш) всех реализаций пары; не зарегистрированная пара — отказ ДО расчёта. Результат в реестр: у контроля — среднее D1 по реализациям."""
    if not is_registered(c, c.pfx + sfx, h):
        raise RuntimeError(f"пара ({c.pfx + sfx}, h={h}) не зарегистрирована: расчёт отказан до начала")
    frs = [run_one(c, sfx, h, scope, d) for d in c.draws(sfx)]
    q = float(sum(float(evalq.d1(evalq.align({"x": engine.for_eval(f)}), ["x"]).iloc[0]) for f in frs) / len(frs))
    try:
        reestr.record(c.pfx + sfx, q, h=h)
    except reestr.RegistryError:
        pass
    return frs
