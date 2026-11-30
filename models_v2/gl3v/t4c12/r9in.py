"""Р7-C12, K12-0: компоненты версий FIX R9 для упрощения каналов (карточка C12 разд. 1, Г2) — с PIN sha256 файлов и КЛ из строки манифеста R9 этой компоненты (37).

Правило роли объявлено до счёта: компонента канала = версия FIX R9 той же модели и h с ролью «рекомендованная (простая)»: h5 L — `T3S4.h5.S1` (КЛ1, одно зерно, 15 входов); h22 X — `T2S4.Kc` (КЛ0, одно зерно, глубина 3).
Живой FIX не читается (классы № 146, 222 (б), 178): sha и КЛ зашиты ниже (из манифестов R9, коммит 5c425631); сверка с манифестом — тест. Чтение рядов — `t4c7.inputs.read_series` (КЛ1 — `kal.calc` по закрытым парам),
файлы рядов читаются только после совпадения sha. Ничего не пишет."""
from __future__ import annotations

import hashlib

import pandas as pd

from models_v2.gl3v.t4c7 import inputs as c7in

R = c7in.R
PIN = {  # sha256 файлов (манифесты FIX_h5.json, FIX_h22.json, выпуск R9); пути от data/regen/gl3v/
    "T3/T3S4.h5.S1.h5.s42.parquet": "f76869f8fac0a984235a35b52fffc3837a1b42ace22f93fc490f43d0fdfc9fd2",
    "T3/T3S4.h5.S1.full.h5.s42.parquet": "2a724974d53935747f76c274c16d6e99786ab1a931d595d13d3746d888cd8fd9",
    "U/T2S4/Kc_h22_s42.parquet": "a66a8becd0f23ad631266356e944656ea5b77bfe73aa6b36371eb7dbaf2228a3",
}
L5S4 = c7in.Ser("T3S4.h5.S1", "rawcal", "LightGBM", "KL1", {"dev": [["T3/T3S4.h5.S1.h5.s42.parquet"]], "full": [["T3/T3S4.h5.S1.h5.s42.parquet", "T3/T3S4.h5.S1.full.h5.s42.parquet"]]}, 15)
X22KC = c7in.Ser("T2S4.Kc", "raw", "XGBoost", "KL0", {"dev": [["U/T2S4/Kc_h22_s42.parquet"]], "full": [["U/T2S4/Kc_h22_s42.parquet"]]}, 1)
MANIFEST = {  # (h, series_id) -> (КЛ манифеста, роли манифеста)
    (5, "T3S4.h5.S1"): ("KL1", ("simplest", "recommended")),
    (22, "T2S4.Kc"): ("KL0", ("exact", "simplest", "recommended")),
}


class NotFrozen(Exception):
    """sha256 файла версии R9 не совпал с PIN."""


def verify(s: c7in.Ser) -> None:
    for p in sorted({p for w in s.files.values() for g in w for p in g}):
        if p not in PIN:
            raise NotFrozen(f"{p}: нет в PIN")
        got = hashlib.sha256((c7in.ROOT / R / p).read_bytes()).hexdigest()
        if got != PIN[p]:
            raise NotFrozen(f"{p}: sha256 {got} не совпал с PIN {PIN[p]}: файл подменён или пересчитан; счёт отказан")


def series(s: c7in.Ser, h: int, scope: str) -> pd.DataFrame:
    """date, ticker, rv, tp, lf (ln F версии, КЛ по манифесту R9), lc; строки не позже границы окна."""
    verify(s)
    K = c7in.keys(c7in.END[scope], (h,))
    d = c7in.read_series(s, h, scope, K)
    if scope == "dev" and (d["tp"].max() > c7in.DEV_END or d["date"].max() > c7in.DEV_END):
        raise c7in.SpecMismatch(f"{s.sid} h{h}: строки за границей dev")
    return d
