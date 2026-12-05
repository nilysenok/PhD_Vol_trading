"""Лист В15-S0: имена 211 внешних признаков -> (группа, источник, вид) и правила доступности значения на момент прогноза d.

Момент прогноза d — 18:50 МСК даты d (требование владельца, `docs/otchety/2026-10-25_vneshnie_dannye.md`, п. 0). Правило доступности — функция источника, не признака:
- `bars`  : индекс считается по 10-минутным барам; на d доступны бары с begin <= 18:50 даты d;
- `lt`    : наблюдение с меткой D доступно на d, только если D < d (биржи США закрываются после 18:50 МСК; фьючерс si_fut — 23:50; DFF — на следующий день);
- `le`    : метка D <= d (ставка ЦБ: решение объявлено до даты вступления в силу);
- `m30`   : месячный ряд: доступен с (конец месяца метки + 30 дней) — граница проекта; даты публикации в данных нет (кроме cpi_us: календарь BLS).
`PROOF` — чем подтверждена дата доступности: «данные» (бары, календарь публикаций в репозитории данных), «часы биржи» (общеизвестное расписание торгов), «нет» (в данных даты нет).
"""
from __future__ import annotations

import json
from pathlib import Path

IDX = ("MOEXMM", "IMOEX", "MOEXTL", "MOEXEU", "CNYRUB_TOM", "RVI", "MOEXCH", "MOEXFN", "MOEXCN", "RGBI", "MOEXOG")
YAHOO = ("brent", "vix", "sp500", "gold", "dxy", "eem", "wti", "tbill_3m", "treasury_10y", "treasury_5y")
MACRO = ("cpi_ru", "cpi_us", "unemp_us", "m2_ru", "pmi_ru", "key_rate_cbr", "fed_rate", "si_fut")
MONTHLY = ("cpi_ru", "cpi_us", "unemp_us", "m2_ru", "pmi_ru")
IDX_KINDS = ("lag1", "ret1", "ret5", "ret22", "ma5", "ma22", "vol22")
MAC_KINDS = ("lag1", "diff1", "diff22")
RULE = {**{t: "bars" for t in IDX}, **{y: "lt" for y in YAHOO}, **{m: "m30" for m in MONTHLY}, "key_rate_cbr": "le", "fed_rate": "lt", "si_fut": "lt"}
PROOF = {**{t: "данные" for t in IDX}, **{y: "часы биржи" for y in YAHOO}, "cpi_us": "данные", "cpi_ru": "нет", "unemp_us": "нет", "m2_ru": "нет", "pmi_ru": "нет",
         "key_rate_cbr": "данные", "fed_rate": "нет", "si_fut": "часы биржи"}
OWN_N, EXT_N = 23, 211


def feature_cols(root) -> list:
    """234 имени из config.json диссертации (порядок файла)."""
    cols = json.loads((Path(root) / "moex_volatility/data/prepared/config.json").read_text())["feature_cols"]
    if len(cols) != OWN_N + EXT_N:
        raise ValueError(f"в config.json {len(cols)} признаков, ожидалось 234")
    return cols


def parse(name: str) -> tuple:
    """(группа idx|yahoo|macro, источник, вид) внешнего признака; вид level для уровня ряда. Неизвестное имя — ValueError."""
    for t in IDX:
        if name in (f"rv_{t}", f"close_{t}"):
            return "idx", t, "level_" + name.split("_")[0]
        if name.startswith(f"idx_{t}_rv_annualized_") and name.rsplit("_", 1)[1] in IDX_KINDS:
            return "idx", t, name.rsplit("_", 1)[1]
    for y in YAHOO:
        if name == y:
            return "yahoo", y, "level"
        if name.startswith(f"yahoo_{y}_") and name[len(f"yahoo_{y}_"):] in IDX_KINDS:
            return "yahoo", y, name[len(f"yahoo_{y}_"):]
    for m in MACRO:
        if name == m:
            return "macro", m, "level"
        if name.startswith(m + "_") and name[len(m) + 1:] in MAC_KINDS:
            return "macro", m, name[len(m) + 1:]
    raise ValueError(f"неизвестное имя внешнего признака {name!r}")


def split_cols(cols: list) -> tuple:
    """(23 собственных, 211 внешних) по порядку config.json; число внешних проверяется."""
    own, ext = cols[:OWN_N], cols[OWN_N:]
    if len(ext) != EXT_N:
        raise ValueError("внешних признаков не 211")
    return own, ext
