"""Реестр пакетов ступеней для обёртки st30: имена ступеней, горизонты, готовность, формы, чтение строк — по пакету, а не по `ocenka.FORMS` напрямую.

Пакет (`Package`) — что обёртке нужно знать о ступенях: `stages` {имя: {"hs": (h, …)}}; `ready(stage, h) -> (готово, нужно)` ячеек (прогнозы не читаются); `forms(stage, h)` — формы, определённые у ступени;
`frames(stage, rows) -> {форма: DataFrame(date, ticker, rv, f)}` (строки в порядке `rows`); `rows(stage, h, window)` — прогнозы якорей окна `dev` (2017–2021, цель ≤ 31.12.2021) или `full` (2017–2025, цели конца
декабря 2025 заполнены из панели); `harj(h)` — ряд HAR-J K14 (date, ticker, rv, f, tdate); `register()` — регистрация ступеней в процессе. Пакет круга 8 — `st27_*` (`default_st27`);
пакет круга 9 — `st29_stages.API30` (словарь с теми же ключами; см. журнал листа К9-Л3), подключается, если модуль есть: `load_all()`.
"""
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import ocenka, st26_cel, st26_metrika as MK
from .consts import CELLS

DEV = {"years": MK.YEARS_DEV, "tmax": MK.TMAX_DEV}
FULL = {"years": MK.YEARS_FULL, "tmax": None}


class Unknown(Exception):
    """Ступень не принадлежит ни одному зарегистрированному пакету."""


def fill_targets(rows: pd.DataFrame, new: pd.DataFrame) -> tuple:
    """(строки с целью, заполнено, осталось пустых): у строк без цели (rv, tdate пусты) цель берётся из `new` (ticker, date, tp, rv) по (бумага, дата прогноза); заданные цели не меняются."""
    out = rows.copy()
    empty = out["rv"].isna() | out["tdate"].isna()
    m = out.loc[empty, ["ticker", "date"]].merge(new, on=["ticker", "date"], how="left")
    got = m["rv"].notna().to_numpy()
    idx = out.index[empty][got]
    out.loc[idx, "rv"] = m["rv"].to_numpy()[got]
    out.loc[idx, "tdate"] = m["tp"].to_numpy()[got]
    return out, int(got.sum()), int(empty.sum() - got.sum())


class _Targets:
    """Цели конца декабря 2025 по h (`st26_cel`), считаются один раз за процесс."""
    cache: dict = {}

    @classmethod
    def get(cls, h: int) -> pd.DataFrame:
        if not cls.cache:
            m, ext = st26_cel.extended_matrix()
            cls.cache = {k: st26_cel.new_rows(m, ext, k) for k in st26_cel.EXPECT_NEW}
        return cls.cache[h]


def default_rows(stage: str, h: int, window: str, root=CELLS) -> pd.DataFrame | None:
    """Прогнозы якорей окна; `full` — со строками конца декабря 2025 (число заполненных = ожидаемому `st26_cel.EXPECT_NEW`, иначе ValueError). Нет ячеек — None."""
    w = DEV if window == "dev" else FULL
    rows = ocenka.read_stage(stage, h, w["years"], w["tmax"], root)
    if rows is None or window == "dev":
        return rows
    rows, got, left = fill_targets(rows, _Targets.get(h))
    if got != st26_cel.EXPECT_NEW[h] or left:
        raise ValueError(f"{stage} h{h}: цели конца декабря 2025 — заполнено {got} (ожидалось {st26_cel.EXPECT_NEW[h]}), без цели осталось {left}")
    return rows


def default_harj(h: int) -> pd.DataFrame:
    """Ряд HAR-J K14 из копии HAR-J (только чтение), столбец даты цели — tdate."""
    return pd.read_parquet(MK.K14_DIR / MK.k14_file(h)).rename(columns={"tp": "tdate"})


def default_frames(stage: str, rows: pd.DataFrame) -> dict:
    return ocenka.form_frames(rows)


@dataclass
class Package:
    name: str
    stages: dict
    ready: Callable
    forms: Callable
    frames: Callable = default_frames
    rows: Callable = default_rows
    harj: Callable = default_harj
    register: Callable = lambda: None


PACKAGES: dict = {}


def register_package(pkg: Package) -> None:
    PACKAGES[pkg.name] = pkg


def package_of(stage: str) -> Package:
    for p in PACKAGES.values():
        if stage in p.stages:
            return p
    raise Unknown(f"ступень {stage} не принадлежит ни одному пакету ({', '.join(PACKAGES) or 'реестр пуст'})")


def hs_of(stage: str) -> tuple:
    return tuple(package_of(stage).stages[stage]["hs"])


def default_st27() -> Package:
    """Пакет круга 8: ступени `st27_*` на ряде опоры; готова ячейка с ТЕКУЩИМ ключом (код, ряд опоры) и остатками."""
    from . import consts, st14_forms, st27_run, st27_stages as S
    from .consts import ANCHORS as A
    from models_v2.gl3v.common import data
    box: dict = {}

    def ctx() -> dict:
        if "ctx" not in box:
            if "T12_25k12" not in consts.STAGES:  # ступени ещё не зарегистрированы в процессе (register сбрасывает формы — включаем снова)
                register()
            box["ctx"] = S.make_ctx(data.feature_cols())
        return box["ctx"]

    def ready(stage: str, h: int) -> tuple:
        c = ctx()
        ok = sum(bool(st27_run.is_done(stage, t, h, y, S.key(c, stage, t, h, y))) for t in data.TICKERS for y in A)
        return ok, len(data.TICKERS) * len(A)

    def register() -> None:
        S.register()
        st14_forms.enable()  # после register: он сбрасывает список форм

    return Package("st27", {s: {"hs": tuple(v["hs"])} for s, v in S.ST27.items()}, ready, lambda stage, h: tuple(st14_forms.FORMS11), register=register)


def _ladder(name: str, S, F, stages: dict, probe: str, names: tuple, g0: bool) -> Package:
    """Пакет ступеней на рядах опор: S — модуль реестра (`key`, `make_ctx`, `register`), F — модуль форм, `stages` — {ступень: {"hs": …}}, `probe` — ступень-метка регистрации, `names` — опоры
    контекста ключей, `g0` — включать форму G0. Круг 9: ступени `st29_*` (опоры k, g, m; связи q и c). Готова ячейка с ТЕКУЩИМ ключом (код, ряд опоры, связь) и остатками (`st29_run.is_done`); у ячеек `no_train` ключ тот же.
    Формы — `st29_forms.stage_forms` (q: G0; c и `T26s_0`: одиннадцать прежних), кадры — `st29_forms.form_frames`; строки — штатное чтение ячеек (цели конца декабря 2025 — из панели)."""
    from . import consts, st14_forms, st29_run, st33_g0
    from .consts import ANCHORS as A
    from models_v2.gl3v.common import data
    box: dict = {}

    def register() -> None:
        S.register()
        st14_forms.enable()  # register сбрасывает список форм
        if g0:
            st33_g0.enable()

    def ctx() -> dict:
        if "ctx" not in box:
            if probe not in consts.STAGES:
                register()
            box["ctx"] = S.make_ctx(data.feature_cols(), names)
        return box["ctx"]

    def ready(stage: str, h: int) -> tuple:
        c = ctx()
        ok = sum(bool(st29_run.is_done(stage, t, h, y, S.key(c, stage, t, h, y))) for t in data.TICKERS for y in A)
        return ok, len(data.TICKERS) * len(A)

    return Package(name, {s: {"hs": tuple(v["hs"])} for s, v in stages.items()}, ready, lambda stage, h: F.stage_forms(stage), frames=F.form_frames, register=register)


def default_st29() -> Package:
    """Пакет круга 9 (`st29_*`); ступени круга 10, которые `st32_stages.register()` кладёт в тот же реестр `ST29`, в него не входят."""
    from . import st29_forms as F, st29_stages as S
    return _ladder("st29", S, F, {s: v for s, v in S.ST29.items() if s.startswith(("T26", "T12_26"))}, "T12_26kqv100", tuple(S.O.OPORY), g0=True)


def default_st32() -> Package:
    """Пакет круга 10 (`st32_*`, лист К10-Л2): 13 опор (`st32_opora.OPORY`), формы — прежние одиннадцать (`st32_forms`, API листа)."""
    from . import st32_forms as F, st32_stages as S
    return _ladder("st32", S, F, S.ST32, next(iter(S.ST32)), tuple(S.O.OPORY), g0=False)


def default_st35() -> Package:
    """Пакет круга 11 (`st35_*`, лист К11-Л2): ступени `T28o_0`, `T28ov{u}`, `T28ob{u}` (и деревья-источники); восемь опор (`st35_opora.NAMES`), формы — прежние одиннадцать (`st35_forms`).
    Готова ячейка с ТЕКУЩИМ ключом (у производных — ещё ключ ячейки источника: нет источника — не готова) и остатками."""
    from . import st35_forms as F, st35_stages as S
    return _ladder("st35", S, F, S.ST35, next(iter(S.ST35)), tuple(S.O.NAMES), g0=False)


def load_all(krug: int | None = None) -> None:
    """Подключает пакеты, которых ещё нет в реестре: круг 8 (st27) и, если модуль есть, круг 9: `st29_stages.API30` (если задан), иначе `default_st29`; для круга ≥ 10 — ещё `st32` (`API30` или
    `default_st32`)."""
    if "st27" not in PACKAGES:
        register_package(default_st27())
    name = f"{__package__}.st29_stages"
    if "st29" not in PACKAGES and importlib.util.find_spec(name) is not None:
        api = getattr(importlib.import_module(name), "API30", None)
        if api is not None:
            register_package(Package("st29", **{k: v for k, v in api.items() if k != "name"}))
        else:
            register_package(default_st29())
    name = f"{__package__}.st32_stages"
    if krug is not None and krug >= 10 and "st32" not in PACKAGES and importlib.util.find_spec(name) is not None:
        api = getattr(importlib.import_module(name), "API30", None)
        register_package(Package("st32", **{k: v for k, v in api.items() if k != "name"}) if api is not None else default_st32())
    name = f"{__package__}.st35_stages"
    if krug is not None and krug >= 11 and "st35" not in PACKAGES and importlib.util.find_spec(name) is not None:
        register_package(default_st35())


def finite_frames(pkg: Package, stage: str, rows: pd.DataFrame, forms) -> list:
    """Формы, которых нет среди `pkg.frames` или у которых прогноз не конечен (строки с целью): список названий — для отказа до записи."""
    fr, bad = pkg.frames(stage, rows), []
    known = rows["rv"].notna().to_numpy()
    for f in forms:
        if f not in fr or not np.isfinite(fr[f]["f"].to_numpy()[known]).all():
            bad.append(f)
    return bad
