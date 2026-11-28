"""Таблицы 2.1–2.4: выборка, индексы MOEX, глобальные активы, макро — первоначальные (docx) и фактические (код, config.json, SOSTAV_17, отчёт М0)."""
from __future__ import annotations

import csv
import re

from . import src, t_m0, t_sostav

SRC_FACT = "расчёты: models_v2/gl3v/common/data.py TICKERS; признаки: moex_volatility/data/prepared/config.json"


def _tickers() -> tuple:
    return tuple(src.literal(src.GL / "common/data.py", "TICKERS"))


def _sostav_notes() -> dict:
    """SOSTAV_17.md: тикер -> (компания, сектор, примечание); для «нет в первоисточнике» сектор — из примечания (подтвердить)."""
    out = {}
    for ln in src.SOSTAV_MD.read_text().splitlines():
        m = re.match(r"^\| \d+ \| ([A-Z]{4}) \| (.+?) \| (.+?) \| (.*?) \|$", ln)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3), m.group(4))
    return out


def _names() -> dict:
    with open(src.TICKER_NAMES, newline="", encoding="utf-8") as f:
        return {r["ticker"]: r["name"] for r in csv.DictReader(f)}


HOW_FACT = ("название эмитента — DATA/SOSTAV_17.md п. 4 (примечание, подтвердить), сверено с moex_discovery tickers_list.csv без суффикса типа акции; "
            "сектор — DATA/SOSTAV_17.md (примечание, подтвердить)")


def issuer(note: str, listed: str, t: str) -> str:
    """Название эмитента из примечания SOSTAV_17 («…; X (подтвердить)»); имя из tickers_list без суффикса типа акции («ао», «-ао», «ап») обязано быть началом названия."""
    nm = re.sub(r"\s*\(подтвердить\)\s*$", "", re.sub(r"^название\s*[—-]\s*", "", note.split(";", 1)[1].strip())).strip() if ";" in note else ""
    base = re.sub(r"[\s-]*(ао|ап)$", "", listed).strip()
    if not nm or not base or not nm.startswith(base):
        raise ValueError(f"{t}: название эмитента в SOSTAV_17 «{nm}» не согласуется с tickers_list «{listed}»")
    return nm


def t21() -> list:
    docx = {lab.split(": ")[1]: v for lab, v in src.ishodnye("Таблица 2.1")}
    notes, names, sos = _sostav_notes(), _names(), t_sostav.load()
    calc = _tickers()
    bad = t_sostav.check_archive(sos, calc)
    if bad:
        raise ValueError("; ".join(bad))
    rows = []
    for t in list(calc) + [x for x in docx if x not in calc]:
        d = docx.get(t, {})
        comp, sect, how = d.get("Компания", ""), d.get("Сектор", ""), "docx"
        if t in calc and not d:
            c0, s0, note = notes.get(t, ("", "", ""))
            m = re.match(r"(?:сектор проекта: )?([^;]+); ?(.*)", note)
            comp = issuer(note, names.get(t, ""), t)
            sect = m.group(1).strip() if m else ""
            how = HOW_FACT
        out = "не входит в архивный состав"
        rows.append({"ticker": t, "archive_17": "да" if t in calc else "нет", "company_docx": d.get("Компания", t_sostav.NO_DOCX),
                     "sector_docx": d.get("Сектор", t_sostav.NO_DOCX), "in_docx": "да" if d else "нет", "in_calc": "да" if t in calc else "нет",
                     **t_sostav.membership(t, sos), "company_fact": comp if t in calc else out, "sector_fact": sect if t in calc else out,
                     "fact_source": how if t in calc else "в расчётах нет", "docx_number": "2.1"})
    return rows


def _assets_rows(table: str, fact_assets: list, per_asset: dict, col_desc: str, extra) -> list:
    docx = {lab.split(": ")[1]: v for lab, v in src.ishodnye(table)}
    rows = []
    for a in list(docx) + [x for x in fact_assets if x not in docx]:
        d = docx.get(a, {})
        rows.append({"asset": a, "description_docx": d.get(col_desc, ""), "in_docx": "да" if d else "нет",
                     "in_features": "да" if a in fact_assets else "нет", "features_fact": per_asset.get(a, 0), **extra(a, d)})
    return rows


def _av(a: str, cols: list, m0: tuple) -> dict:
    inv, vrows, table = m0
    if a not in inv:
        return {"known_at_msk": "нет источника: ряда нет в m0/inventar.csv", "lag_in_code": "", "lag_required": "", "m0_verdict": "", "ffill_share": "",
                "pit_changed": "", "pit_share_rows": "", "pit_rule": "", "availability_source": "нет"}
    return t_m0.availability(a, cols, inv, vrows, table)


def t22_t23_t24(cols: list) -> tuple:
    g = src.groups(cols)
    m0 = (t_m0.inventar(), t_m0.verdict_rows(), t_m0.pit())
    idx = {a: len([c for c in g["idx"] if c in (f"rv_{a}", f"close_{a}") or c.startswith(f"idx_{a}_")]) for a in g["idx_assets"]}
    glb = {a: len([c for c in g["glob"] if c == a or c.startswith(f"yahoo_{a}_")]) for a in g["glob_assets"]}
    mac = {a: len([c for c in g["macro"] if c == a or c.startswith(f"{a}_")]) for a in g["macro_assets"]}
    o25 = {lab.split(": ")[1]: v for lab, v in src.ishodnye("Таблица 2.5")}
    per = lambda k: o25[k]["Признаков на актив"]  # noqa: E731
    t22 = _assets_rows("Таблица 2.2", g["idx_assets"], idx, "Описание",
                       lambda a, d: {"features_orig": per("Секторальные индексы MOEX"), "docx_number": "2.2",
                                     "feature_names": "rv_A, close_A, idx_A_rv_annualized_{lag1,ret1,ret5,ret22,ma5,ma22,vol22}", **_av(a, cols, m0)})
    t23 = _assets_rows("Таблица 2.3", g["glob_assets"], glb, "Описание",
                       lambda a, d: {"features_orig": per("Глобальные активы"), "docx_number": "2.3", "source_docx": "Yahoo Finance (docx 2.5)",
                                     "lag_columns": "yahoo_A_lag1 в наборе" if f"yahoo_{a}_lag1" in cols else "нет",
                                     "availability_check": t_m0.availability_text(_av(a, cols, m0)), **_av(a, cols, m0)})
    days = src.literal(src.GL / "common/data.py", "DAYS_SINCE")
    t24 = _assets_rows("Таблица 2.4", g["macro_assets"], mac, "Описание",
                       lambda a, d: {"features_orig": per("Макроэкономические индикаторы"), "docx_number": "2.4",
                                     "source_docx": d.get("Источник", ""), "frequency_docx": d.get("Частота", ""),
                                     "lag_columns": f"{a}_lag1, {a}_diff1, {a}_diff22" if f"{a}_diff22" in cols else "нет",
                                     "days_since_upd_outside_234": "да" if f"{a}_days_since_upd" in days else "нет",
                                     "publication_delay": t_m0.publication_text(_av(a, cols, m0)), **_av(a, cols, m0)})
    return t21(), t22, t23, t24
