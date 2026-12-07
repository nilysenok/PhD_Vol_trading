"""Реестр обёртки круга 7 (лист Л8): какие пакеты ступеней подключены, на каких горизонтах ступень посчитана, какие формы у неё определены.

Новые пакеты — ОДНА таблица `NEW_PACKAGES`: добавить пакет = дописать одну строку (имя модуля `stNN_stages`). Пакет подключается, если модуль существует (`find_spec`);
нет модуля — пакет пропускается, обёртка не падает (листы st19–st21 пишутся параллельно). Модуль пакета обязан иметь `register()`; необязательное `HS_BY_STAGE` {ступень: (h, …)}
сообщает горизонты ступени (по умолчанию h5 и h22; слои st16 и T20m / T20ms — только h22).
Реестры процесса (`consts.STAGES`, `otchet_vybor.N_BY_KIND`, `st2_stages.ST2`, формы модулей) `register_all` меняет; возвращает их как были `restored()` — для тестов и команд.
"""
from __future__ import annotations

import importlib
import importlib.util
from contextlib import contextmanager
from pathlib import Path

import pyarrow.parquet as pq

from models_v2.gl3v.common import data

from . import consts, st6_ostatki, st13_stages, st14_forms, st14_stages, store
from .consts import ANCHORS, CELLS

NEW_PACKAGES = ("st15_stages", "st16_stages", "st17_stages", "st18_stages", "st19_stages", "st20_stages", "st21_stages")  # одна таблица: новый пакет — одна строка
EXTRA_PACKAGES = ("st27_stages", "st29_stages", "st32_stages", "st35_stages")  # пакеты кругов 8–11 (реестры ST27 / ST29 / ST32 со своими «hs»); вне `loaded()`: страж st22 ждёт у модулей `loaded()` реестры ST15–ST21
HS = (5, 22)
SVERKA = {"T12_18gp12_d": (1, 5, 22)}  # сверка IRAO новой версии (X-021 п. 2): три горизонта; справка, в выбор круга 7 не входит; строки h1 — вне правила круга 7
FORMS11 = st14_forms.FORMS11


def loaded() -> dict:
    """{имя модуля: модуль} подключённых пакетов (существующие файлы); отсутствующие пропускаются."""
    out = {}
    for name in NEW_PACKAGES:
        if importlib.util.find_spec(f"{__package__}.{name}") is not None:
            out[name] = importlib.import_module(f"{__package__}.{name}")
    return out


def loaded_extra() -> dict:
    """{имя модуля: модуль} существующих пакетов кругов 8–10 (`EXTRA_PACKAGES`); отсутствующие (st32 до листа К10-Л2) пропускаются."""
    return {n: importlib.import_module(f"{__package__}.{n}") for n in EXTRA_PACKAGES if importlib.util.find_spec(f"{__package__}.{n}") is not None}


def register_all() -> list:
    """Ступени сверки st13, круга 6 (внутри — прежние), всех существующих новых пакетов и пакетов кругов 8–10; затем одиннадцать форм (ПОСЛЕДНИМ: register сбрасывает список). Возвращает имена подключённых пакетов st15–st21."""
    st13_stages.register()
    st14_stages.register()
    mods = loaded()
    m32 = loaded_extra().get("st32_stages")
    st32 = dict(m32.ST32) if m32 is not None else None  # `st35_stages.register()` кладёт ступени круга 11 и в ST32 — реестр круга 10 остаётся прежним (страж `st32_kljuch`)
    for m in (*mods.values(), *loaded_extra().values()):
        m.register()
    if m32 is not None:
        m32.ST32.clear()
        m32.ST32.update(st32)
    st14_forms.enable()
    return list(mods)


def layered(stage: str) -> bool:
    """Ступень слоя st16: ячейка хранит прогноз по формам (`f_<форма>`), а не `yhat`."""
    m = loaded().get("st16_stages")
    return m is not None and stage in m.ST16


def hs_of(stage: str) -> tuple:
    """Горизонты, на которых у ступени есть ячейки: слои st16 — h22; ступени с `HS_BY_STAGE` или `ST17[..]["hs"]` — свои; остальные — h5 и h22 (h1 в круге 7 не считается)."""
    if stage in SVERKA:
        return SVERKA[stage]
    for m in loaded().values():
        if stage in getattr(m, "HS_BY_STAGE", {}):
            return tuple(m.HS_BY_STAGE[stage])
        if stage in getattr(m, "ST17", {}):
            return tuple(m.ST17[stage]["hs"])
    for m in loaded_extra().values():
        for reg in (getattr(m, n, {}) for n in ("ST27", "ST29", "ST32")):
            if stage in reg:
                return tuple(reg[stage]["hs"])
    return (22,) if layered(stage) else HS


def is_ref(stage: str) -> bool:
    """Справочная ступень (опора без деревьев, имя на «_0», и сверки st13) или общая модель по всем бумагам: в выбор круга 7 не входит."""
    from . import otchet_odnost
    return stage.endswith("_0") or stage in otchet_odnost.SPRAVKA or stage in SVERKA or consts.STAGES[stage][1]


def ready7(stage: str, root: Path = CELLS) -> tuple:
    """(готово, нужно) ячеек на горизонтах ступени (h5 / h22; у слоёв — h22); как `otchet_popytki.ready`, но без h1."""
    names = ["ALL"] if consts.STAGES[stage][1] else list(data.TICKERS)
    ok = need = 0
    for t in names:
        for h in hs_of(stage):
            for y in ANCHORS:
                pq_, js = store.paths(stage, t, h, y, root)
                ok += int(pq_.exists() and js.exists() and '"key"' in js.read_text())
                need += 1
    return ok, need


def ostatki_ready(stage: str, root: Path = CELLS) -> bool:
    """Остатки валидации для формы Т2в есть у всех ячеек ступени на её горизонтах."""
    return all(st6_ostatki.is_done(stage, t, h, y, root) for t in data.TICKERS for h in hs_of(stage) for y in ANCHORS)


def forms_of(stage: str, root: Path = CELLS) -> tuple:
    """Определённые формы ступени из одиннадцати: у слоя — те, чей столбец f_<форма> есть в ячейке; у прочих Т2в — только при полных остатках валидации (ячейки Т19о — файл остатков с √(1 − w))."""
    if layered(stage):
        pq_ = store.paths(stage, data.TICKERS[0], hs_of(stage)[0], ANCHORS[0], root)[0]
        names = set(pq.read_schema(pq_).names) if pq_.exists() else set()
        return tuple(f for f in FORMS11 if f"f_{f}" in names)
    return FORMS11 if ostatki_ready(stage, root) else tuple(f for f in FORMS11 if f != "T2v")


def unready_pairs(pairs, root: Path = CELLS) -> list:
    """Пары (ступень, форма), у которых прогноз формы не готов: у слоя st16 — нет столбца `f_<форма>` в ячейках (T2v слоя — столбец, не остатки валидации);
    у прочих — только T2v без полных остатков валидации. Файлы читаются не глубже схемы parquet и маркеров остатков; прогнозы не читаются."""
    cache, bad = {}, []
    for s, f in dict.fromkeys(pairs):
        if layered(s):
            ok = f in cache.setdefault(s, forms_of(s, root))
        else:
            ok = f != "T2v" or cache.setdefault(s, ostatki_ready(s, root))
        if not ok:
            bad.append((s, f))
    return bad


@contextmanager
def restored():
    """Реестры процесса (ступени, число входов, st2.ST2, формы и обёртки ocenka) возвращаются как были — вызывающий регистрирует внутри `with`."""
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy, otchet_vybor, st2_stages
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    mods = (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy)
    forms, fns = [m.FORMS for m in mods], (ocenka.read_stage, ocenka.form_frames)
    m29 = loaded_extra().get("st29_stages")  # `st32_stages.register()` кладёт ступени круга 10 в его реестр ST29
    st29 = dict(m29.ST29) if m29 is not None else None
    m32 = loaded_extra().get("st32_stages")  # `st35_stages.register()` кладёт ступени круга 11 (кроме производных) и в его реестр ST32
    st32 = dict(m32.ST32) if m32 is not None else None
    try:
        yield
    finally:
        if m29 is not None:
            m29.ST29.clear()
            m29.ST29.update(st29)
        if m32 is not None:
            m32.ST32.clear()
            m32.ST32.update(st32)
        for d, s in zip(dicts, snaps):
            d.clear()
            d.update(s)
        for m, f in zip(mods, forms):
            m.FORMS = f
        ocenka.read_stage, ocenka.form_frames = fns
