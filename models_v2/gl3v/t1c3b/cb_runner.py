"""T1 цикл 3B: регистрация до расчёта, расчёт только зарегистрированной пары, кэш с ключом (Д5), запись рядов и результата в реестр.
Контроль CB — одна зарегистрированная пара (id, h) на 20 реализаций (ряды `T1-C3B-CB_d{jj}_h{h}`)."""
from __future__ import annotations

import hashlib
import io

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c3b import cb_engine, cb_spec

CYCLE = "3B"
CARD = engine.ROOT / "docs/otchety/gl3v/T1/C3B/C3B_CARD.md"
_DATA: list = []


def card_sha() -> str:
    """sha256 карточки; нет файла — отказ (карточка пишется до регистрации)."""
    if not CARD.exists():
        raise RuntimeError(f"нет карточки {CARD.name}: регистрация и расчёт отказаны")
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


def data_sha() -> str:
    if not _DATA:
        _DATA.append(cb_engine.data_sha())
    return _DATA[0]


def key_of(role: str, h: int, scope: str, draw: int | None) -> str:
    cfg = cb_spec.HARC
    return hashlib.sha256("|".join([cb_engine.code_sha(), cb_engine.params_sha(cfg, role), data_sha(), str(h), scope, str(draw), card_sha()]).encode()).hexdigest()


def is_registered(id: str, h: int) -> bool:
    return any(r["kind"] == "reg" and r["id"] == id and r.get("h") == str(h) and r["cycle"] == CYCLE and r["team"] == "T1" for r in reestr.read())


def register(id: str, h: int, scope: str = "dev", role: str = "select") -> bool:
    """Строка реестра ДО расчёта; True — записана новая, False — пара уже была."""
    note = f"role={role};card={card_sha()[:8]}" + (f";seed={cb_spec.SEED};k={cb_spec.K_DRAWS}" if role == "control" else "")
    try:
        reestr.register(id, "T1", CYCLE, scope, cb_engine.code_sha(), cb_engine.params_sha(cb_spec.HARC, role), note=note, h=h)
        return True
    except reestr.RegistryError as e:
        if "уже зарегистрирована" not in str(e):
            raise
        return False


def register_dev() -> int:
    """Все пары dev одной пачкой до первого расчёта (4 пары)."""
    return sum(register(cb_spec.PFX + s, h, "dev", r) for s, r in cb_spec.ITEMS.items() for h in cb_spec.H2)


def path_of(id: str, h: int, draw: int | None) -> tuple:
    stem = f"{id}_h{h}" if draw is None else f"{id}_d{draw:02d}_h{h}"
    return engine.OUT / f"{stem}.parquet", engine.OUT / f"{stem}.key"


def run_one(id: str, h: int, scope: str, role: str, draw: int | None) -> pd.DataFrame:
    path, kp = path_of(id, h, draw)
    k = key_of(role, h, scope, draw)
    if path.exists() and kp.exists() and kp.read_text() == k:
        return pd.read_parquet(path)
    fr = cb_engine.forecast(h, scope, draw)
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


def run(id: str, h: int, scope: str = "dev", role: str = "select") -> list:
    """Расчёт (или кэш) всех реализаций пары → parquet → результат в реестр. Не зарегистрированная пара — отказ ДО расчёта, ничего не пишется."""
    if not is_registered(id, h):
        raise RuntimeError(f"пара ({id}, h={h}) не зарегистрирована: расчёт отказан до начала")
    draws = range(cb_spec.K_DRAWS) if role == "control" else [None]
    frs = [run_one(id, h, scope, role, d) for d in draws]
    q = float(sum(float(evalq.d1(evalq.align({"x": engine.for_eval(f)}), ["x"]).iloc[0]) for f in frs) / len(frs))  # контроль: среднее D1 по реализациям
    try:
        reestr.record(id, q, h=h)
    except reestr.RegistryError:
        pass
    return frs
