"""События слоя K1: свод Д8 и файлы сверки читаются ПОТОКОМ с предикатом на дату реестра (строка с реестром ≥ границы окна в память не попадает).

Правило отбора (одно для dev и full, без ручного списка; В7b, Д8 буквально): событие годно, если `godna` = 1 свода (первичное раскрытие или два независимых подтверждённых источника;
`godna_korr` его не заменяет: он пропускает `net_istochnika`), DPS > 0, `announce_pit` есть и второй источник НЕ «только агрегаторы» (`t4k1.events.aggregator_only`: тип источника не первичный
и хосты ⊆ AGREGATORY). Единицы — `t4k1.events.fix_units` (DPS × k до консолидации k:1 со статусом provider_adjusted, VTBR 5000). Функции `strict_set`, `aggregator_only`, `fix_units`,
`with_gap` — импорт без правки (`t4k1`, `t4c5`). Не вошедшие события считаются по причинам: нет даты объявления / не подтверждено вторым источником (godna_korr = 0) /
второй источник не подтверждён (godna_korr = 1, godna = 0) / только агрегаторы.
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22k import window as W
from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import events as K
from scripts import div_svod as DS

COLS = ["ticker", "record_date", "dps", "announce_pit"]


def read_end(win) -> pd.Timestamp:
    """Реестр строго раньше: dev — 2022-01-01; full — 2026-03-02 (читается в момент вызова)."""
    return W.DEV_END if win.name == "dev" else W.FORBIDDEN_FROM


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def stream_svod(root, end: pd.Timestamp, strict: bool = True) -> tuple:
    """(строки свода с реестром < end, счётчики). Предикат — на каждой строке при чтении; позже границы строка отбрасывается, не сохраняется и не считается.
    `strict` = False — только набор диагностики (`godna_korr`, правило до В7b): нужен лишь для сверки «K1 над F3 = 0,50347», в слой и ворота не идёт."""
    lim, rows, c = end.strftime("%Y-%m-%d"), [], {"прочитано_до_границы": 0, "dps_не_больше_0": 0, "нет_даты_объявления": 0, "не_подтверждено_вторым_источником": 0, "второй_источник_не_подтверждён": 0}
    with open(Path(root) / W.SVOD_REL, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["record_date"] or r["record_date"] >= lim:
                continue
            c["прочитано_до_границы"] += 1
            if not (_num(r["dps_rub"]) or 0) > 0:
                c["dps_не_больше_0"] += 1
            elif int(r["godna_korr"]) != 1:
                c["не_подтверждено_вторым_источником"] += 1
            elif not r["announce_pit"]:  # раньше `godna`: строки 2022+ `net_daty_obyavleniya` имеют godna = 0, но причина — нет даты, а не второй источник
                c["нет_даты_объявления"] += 1
            elif strict and int(r["godna"]) != 1:  # Д8: `godna_korr` пропускает `net_istochnika` (второй источник не подтверждён); в слой — только `godna` = 1
                c["второй_источник_не_подтверждён"] += 1
            else:
                rows.append((r["ticker"], pd.Timestamp(r["record_date"]), float(r["dps_rub"]), pd.Timestamp(r["announce_pit"])))
    return pd.DataFrame(rows, columns=COLS), c


def stream_sverka(root, end: pd.Timestamp) -> list:
    """Строки сверки с реестром < end (как `scripts.div_svod.chitat`: круг 2 перекрывает круг 1 по ключу), предикат — при чтении."""
    lim = end.strftime("%Y-%m-%d")
    files = sorted((p for p in glob.glob(str(Path(root) / W.SVERKA_GLOB)) if Path(p).name != DS.SVOD.name), key=lambda p: ("sverka2" in Path(p).name, p))
    by_key: dict = {}
    for p in files:
        with open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["record_date"] and r["record_date"] < lim:
                    wf = r["src_tablica"] != "2017_2021"
                    by_key[(r["ticker"], r["record_date"], r["src_tablica"], _num(r["dps_rub"]) if wf else None)] = r
    return list(by_key.values())


def split_factors(root) -> list:
    """Обратные сплиты k:1 со статусом provider_adjusted из `data/corporate_actions.csv`: из файла сохраняются только такие строки (остальное не используется)."""
    keep = []
    with open(Path(root) / W.CORP_REL, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if K.SPLIT_RE.search(str(r["kind"])) and r["status"] == "provider_adjusted":
                keep.append(r)
    out = []
    for r in keep:
        out.append((r["ticker"], pd.Timestamp(r["date"]), float(K.SPLIT_RE.search(r["kind"]).group(1))))
    return out


def load(root, win, strict: bool = True) -> tuple:
    """(события K1 в единицах цен: ticker, record_date, dps, announce_pit; счётчики; строки сверки). Окно — предикат на реестр. `strict` — как в `stream_svod`."""
    end = read_end(win)
    ev, cnt = stream_svod(root, end, strict)
    src_rows = stream_sverka(root, end)
    agg = K.aggregator_only(K.source_rows(chitat=lambda: src_rows, read_end=end))
    n0 = len(ev)
    ev = K.strict_set(ev, agg)
    cnt["только_агрегаторы"], cnt["годных_по_правилу"] = n0 - len(ev), len(ev)
    return K.fix_units(ev.assign(dps_raw=ev["dps"]), split_factors(root)), cnt, src_rows


def load_diag(root, win) -> pd.DataFrame:
    """События набора диагностики (правило до В7b: `godna_korr` = 1, без требования `godna`) — только справка для сверки K1 над F3 = 0,50347 (`dev.sverka_table`)."""
    return load(root, win, strict=False)[0]


def gap_date(record: pd.Timestamp, cal: np.ndarray) -> pd.Timestamp:
    """Дата гэпа по правилу `t4c5.events.gap_date`: первый торговый день после last_cum (T+2 до 2023-07-31, далее T+1), сессии — панель окна.

    Отличие от `t4c5`: нет проверки «реестр позже последней сессии → NaT». Свод читается с реестром строго раньше границы окна, так что реестр, выпавший на несессию сразу за последней сессией
    окна (dev: 2021-12-31), имеет ту же дату гэпа, что и в полном прогоне; иначе dev-часть полного прогона расходилась бы с dev-рядом на строках этого события.
    """
    i = int(np.searchsorted(cal, np.datetime64(record), side="right")) - 1
    lag = 1 if record >= EV.T1_OT else 2
    return pd.NaT if i < lag else pd.Timestamp(cal[i - lag + 1])


def with_gap(ev: pd.DataFrame, session_dates: np.ndarray) -> pd.DataFrame:
    """События с датой гэпа (`gap_date`); реестр до начала календаря — события нет."""
    out = ev.assign(gap=[gap_date(r, session_dates) for r in ev["record_date"]])
    return out[out["gap"].notna()].reset_index(drop=True)


def source_classes(ev: pd.DataFrame, src_rows: list, end: pd.Timestamp) -> pd.Series:
    """Тип второго источника каждого события: первичный / неагрегатор / только агрегаторы / нет строки сверки (по ключу бумага, реестр, DPS до единиц цен)."""
    sv = K.source_rows(chitat=lambda: src_rows, read_end=end)
    prim = lambda t: t.startswith("pervichnoe") or "emitent" in t  # noqa: E731
    cls = {(r.ticker, r.record_date, round(float(r.dps), 9)): ("первичный" if prim(r.tip) else "только агрегаторы" if r.hosts and r.hosts <= DS.AGREGATORY else "неагрегатор")
           for r in sv.itertuples(index=False)}
    return pd.Series([cls.get((t, r, round(float(d), 9)), "нет строки сверки") for t, r, d in zip(ev["ticker"], ev["record_date"], ev["dps_raw"])], index=ev.index)
