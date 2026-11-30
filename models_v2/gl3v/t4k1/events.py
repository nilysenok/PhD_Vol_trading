"""Р8-K1 (кодер): чтение дивидендных событий для слоя S-K1 (карточка `T4/K1/K1_CARD.md`, разд. 1–2; толкования (131), (132)).

Только репозиторий. Свод Д8 (`docs/issledovaniya/div_sverka_svod.csv`) читается с отсечкой: строки с реестром >= 2026-03-02 отбрасываются сразу после чтения (мутант № 11).
Годное событие — `godna_korr` = 1, DPS > 0, `announce_pit` есть (как `t4c5.events.load_svod`). **Строгий набор** (Д8, (132)) — минус события, у которых второй источник сверки только агрегаторы
(`scripts/div_svod.AGREGATORY`; первичные источники и «неагрегатор» остаются): класс источника — по файлам сверки (`div_svod.chitat`); событие без строки сверки (2022+, годность по хостам свода) остаётся.
Единицы: сумма до консолидации приводится к единицам цен — DPS × k для реестров раньше даты строки `data/corporate_actions.csv` с видом «обратный сплит k:1» и статусом `provider_adjusted`
(VTBR 5000:1, 2024-07-15: цены баров приведены поставщиком задним числом; сумма свода — в единицах до консолидации; мутант № 7). Дефекты закрытого `t4c5/events.py` там не правятся: здесь свой модуль, `gap_date`, `with_gap`, `g2_rows` — импортом.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from models_v2.gl3v.common.reestr import ROOT
from models_v2.gl3v.t4c5 import events as EV
from scripts import div_svod as DS

READ_END = pd.Timestamp("2026-03-02")
CORP = ROOT / "data/corporate_actions.csv"
SPLIT_RE = re.compile(r"обратный сплит\s*(\d+)\s*:\s*1")
COLS = ["ticker", "record_date", "dps", "announce_pit"]


def read_svod(path=EV.SVOD, read_end: pd.Timestamp = READ_END) -> pd.DataFrame:
    """Годные события свода с реестром < `read_end` (отсечка сразу после чтения): ticker, record_date, dps, announce_pit."""
    s = pd.read_csv(path, parse_dates=["record_date", "announce_pit"])
    s = s[s["record_date"] < read_end]
    s = s[(s["godna_korr"].astype(int) == 1) & (s["dps_rub"] > 0) & s["announce_pit"].notna()]
    return s.rename(columns={"dps_rub": "dps"})[COLS].reset_index(drop=True)


def split_factors(path=CORP) -> list:
    """[(бумага, дата, k)] — обратные сплиты (консолидации) k:1 со статусом provider_adjusted: цены приведены поставщиком, суммы свода — до консолидации."""
    c = pd.read_csv(path)
    out = []
    for r in c.itertuples(index=False):
        m = SPLIT_RE.search(str(r.kind))
        if m and str(r.status) == "provider_adjusted":
            out.append((r.ticker, pd.Timestamp(r.date), float(m.group(1))))
    return out


def fix_units(ev: pd.DataFrame, factors: list | None = None) -> pd.DataFrame:
    """DPS × k для событий бумаги с реестром раньше даты консолидации (в единицах цен барoв)."""
    factors = split_factors() if factors is None else factors
    dps = ev["dps"].to_numpy(float).copy()
    for t, d, k in factors:
        dps = np.where((ev["ticker"].to_numpy() == t) & (ev["record_date"].to_numpy() < np.datetime64(d)), dps * k, dps)
    return ev.assign(dps=dps)


def source_rows(chitat=DS.chitat, read_end: pd.Timestamp = READ_END) -> pd.DataFrame:
    """Строки сверки (круг 2 перекрывает круг 1): ticker, record_date, dps, tip, hosts (хосты второго источника)."""
    rows = []
    for r in chitat():
        if not r.get("record_date") or pd.Timestamp(r["record_date"]) >= read_end:
            continue
        dps = pd.to_numeric(r.get("dps_rub"), errors="coerce")
        rows.append((r["ticker"], pd.Timestamp(r["record_date"]), float(dps) if pd.notna(dps) else np.nan, str(r.get("tip_istochnika") or ""), frozenset(DS.hosty(r.get("source2_url") or ""))))
    return pd.DataFrame(rows, columns=["ticker", "record_date", "dps", "tip", "hosts"]).drop_duplicates(["ticker", "record_date", "dps"], keep="last").reset_index(drop=True)


def aggregator_only(src: pd.DataFrame) -> set:
    """{(бумага, реестр, DPS)}: второй источник — только агрегаторы (не первичный тип источника и хосты ⊆ AGREGATORY)."""
    out = set()
    for r in src.itertuples(index=False):
        primary = r.tip.startswith("pervichnoe") or "emitent" in r.tip
        if not primary and r.hosts and r.hosts <= DS.AGREGATORY:
            out.add((r.ticker, r.record_date, round(float(r.dps), 9)))
    return out


def strict_set(ev: pd.DataFrame, agg: set) -> pd.DataFrame:
    """Событие остаётся, если его нет среди «только агрегаторы» (ключ — бумага, реестр, DPS до пересчёта единиц)."""
    keep = [(t, r, round(float(d), 9)) not in agg for t, r, d in zip(ev["ticker"], ev["record_date"], ev["dps"])]
    return ev[keep].reset_index(drop=True)


def load(strict: bool = True, path=EV.SVOD, read_end: pd.Timestamp = READ_END, chitat=DS.chitat, corp=CORP) -> pd.DataFrame:
    """События слоя: `strict` — строгий набор (K1); иначе свод как есть (K1v, чувствительность к Д8); единицы приведены в обоих."""
    ev = read_svod(path, read_end)
    if strict:
        ev = strict_set(ev, aggregator_only(source_rows(chitat, read_end)))
    return fix_units(ev, split_factors(corp))


def with_gap(ev: pd.DataFrame, cal: np.ndarray) -> pd.DataFrame:
    """Дата гэпа по правилу `t4c5.events.gap_date` (T+2 до 2023-07-31, далее T+1; календарь — сессии панели scope); реестр вне календаря — события нет."""
    return EV.with_gap(ev, cal)


def g2_rows(fr: pd.DataFrame, ev: pd.DataFrame, close: pd.DataFrame) -> np.ndarray:
    """g² по строкам (date, ticker, tp): событие с датой гэпа = t⁺ и announce_pit <= d; P_d — закрытие дня d (`t4c5.events.g2_rows`)."""
    return EV.g2_rows(fr, ev, close)
