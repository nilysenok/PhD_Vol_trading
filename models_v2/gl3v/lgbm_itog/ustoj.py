"""Устойчивость h22 (лист В21-ITOG): справочные строки H22-60.BAG и H22-60.BAGK1 рядом с итоговыми `.K`-версиями. Только чтение; обучений нет.

Итоговые версии не меняются: BAG / BAGK1 — «устойчивая оценка той же конструкции» (ворота № 9 и № 10 не пройдены). Ряды full читаются только те, что уже
открыты воротами (`data/regen/gl3v_lgbm/h22bag/vorota/`), через `session.load_session`: sha256 файла из `VOROTA_REZULTAT.csv` — до чтения, предикат
date < 2026-03-02 — при чтении. Годы и М17 сверяются с `VOROTA_REZULTAT.csv` (1e-9). Вклад года в разность М17: М17 = среднее по бумагам t от (1/n_t)·Σ потерь бумаги;
вклад года y = (1/17)·Σ_t (Σ потерь a − b бумаги t в году y)/n_t; сумма вкладов равна разности М17 точно (при одинаковых строках рядов).
Формулы М17 и QLIKE — `calc`, `common` (своих нет).
"""
from __future__ import annotations

import csv
import json
import re

import pandas as pd

from . import calc, itogovye as it, load, refs, session, ustoj_text

PAIRS = (("H22-60.BAG", "H22-11.ENS.K"), ("H22-60.BAGK1", "H22-18.ENSK1.K"))
SERIES_REL = "data/regen/gl3v_lgbm/h22bag/vorota/{}.full.h22.parquet"
TOL = 1e-9
TOL_SUM = 1e-12
VOROTA_CSV = refs.REPO / "docs/plany/lgbm/VOROTA.csv"
HEAD = ["stable", "k", "year", "m17_stable", "m17_k", "diff", "diff_pct", "contrib", "contrib_share_pct"]
SV_HEAD = ["id", "h", "quantity", "computed", "reference", "source", "tol", "abs_delta", "status"]


def result(cand: str) -> dict:
    """Результат ворот кандидата: М17 full, годы, `.K` справочно по годам, sha ряда, строки, даты, статус, цель."""
    r = next(csv.DictReader(open(refs.VOROTA / cand / "VOROTA_REZULTAT.csv", encoding="utf-8", newline="")))
    if r["candidate"] != cand:
        raise ValueError(f"VOROTA_REZULTAT.csv: кандидат {r['candidate']} ≠ {cand}")
    yr = {int(k): float(v) for k, v in json.loads(r["m17_by_year"]).items()}
    kk = {k: {y: float(v) for y, v in d.items()} for k, d in json.loads(r["k_by_year"]).items()}
    return {"m17_full": float(r["m17_full"]), "years": yr, "k": kk, "sha": r["series_sha256"], "rows": int(r["rows"]), "dates": int(r["dates"]),
            "status": r["status"], "goal": float(r["goal"])}


def load_series(cand: str, res: dict, base=refs.REPO) -> pd.DataFrame:
    """Таблица потерь ряда full кандидата: sha из результата ворот — до чтения, предикат даты при чтении."""
    frames, _ = session.load_session(SERIES_REL.format(cand), res["sha"], base)
    return load.build_L(frames)


def year_contrib(La: pd.DataFrame, Lb: pd.DataFrame) -> dict:
    """Вклад каждого года в разность М17 (a − b); ряды обязаны иметь одни и те же строки (date, ticker), иначе отказ."""
    m = La[["date", "ticker", "year", "a"]].merge(Lb[["date", "ticker", "a"]], on=["date", "ticker"], how="outer", suffixes=("_a", "_b"), indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError(f"ряды разложения имеют разные строки: не в обоих — {int((m['_merge'] != 'both').sum())}")
    m["w"] = (m["a_a"] - m["a_b"]) / m.groupby("ticker")["a_a"].transform("size")
    k = m["ticker"].nunique()
    return {int(y): float(s) / k for y, s in m.groupby("year")["w"].sum().items()}


def _row(cid: str, what: str, got: float, ref: float, src: str, tol: float) -> list:
    d = abs(got - ref)
    return [cid, 22, what, it.f9(got), it.f9(ref), src, f"{tol:.1e}", it.f9(d), "ok" if d <= tol else "FAIL"]


def pair_numbers(cand: str, kid: str, rs_by: dict) -> dict:
    """Числа пары (устойчивая — `.K`): ряды по годам, разности, вклады и строки сверки с результатом ворот."""
    res = result(cand)
    L, kL = load_series(cand, res), rs_by[kid]["L"]
    yst, yk = calc.yearly(L), rs_by[kid]["yearly"]
    stab = {int(y.year): float(y.view_a) for y in yst.itertuples()}
    kv = {int(y.year): float(y.view_a) for y in yk.itertuples()}
    full_s, full_k = calc.m17_period(L), calc.m17_period(kL)
    contrib = year_contrib(L, kL)
    src, ksrc = f"vorota/{cand}/VOROTA_REZULTAT.csv", f"vorota/{cand}/VOROTA_REZULTAT.csv k_by_year"
    ref_k = res["k"][kid]
    sv = [_row(cand, "М17 full", full_s, res["m17_full"], src, TOL)]
    sv += [_row(cand, f"М17 года {y}", stab[y], res["years"][y], src, TOL) for y in calc.YEARS]
    sv += [_row(cand, "строк full", float(len(L)), float(res["rows"]), src, 0.0), _row(cand, "дат full", float(L["date"].nunique()), float(res["dates"]), src, 0.0),
           _row(kid, "М17 full (ряд `.K` из таблиц итога)", full_k, ref_k["all"], ksrc, TOL)]
    sv += [_row(kid, f"М17 года {y} (ряд `.K`)", kv[y], ref_k[str(y)], ksrc, TOL) for y in calc.YEARS]
    sv.append(_row(cand, "сумма вкладов годов = разность М17", sum(contrib.values()), full_s - full_k, "расчёт", TOL_SUM))
    return {"cand": cand, "kid": kid, "res": res, "stab": stab, "k": kv, "m17_stable": full_s, "m17_k": full_k, "contrib": contrib, "sverka": sv}


def openings() -> list:
    """Открытия full за сессию — строки `VOROTA.csv` со статусом «разрешено»: (№, кандидат, h, дата, результат ворот, М17 full, цель)."""
    out = []
    for r in csv.DictReader(open(VOROTA_CSV, encoding="utf-8", newline="")):
        if r["status"].strip() != "разрешено":
            continue
        cand = r["candidate"].strip()
        m = re.search(r"ворота № (\d+)", r["note"])
        h = int(re.match(r"H(\d+)-", cand).group(1))
        m17 = result(cand)["m17_full"] if cand.startswith("H22-60") else refs.vorota(cand)["m17_full"]
        out.append((int(m.group(1)), cand, h, r["date"], refs.gate_status(cand), m17, refs.tseli_target(h)))
    return sorted(out)


def compute(rs: list) -> dict:
    """Все числа листа: пары, открытия, CSV, сверка и тексты (раздел 15 и примечание к таблице владельца)."""
    by = {r["ver"]["id"]: r for r in rs}
    pairs = [pair_numbers(c, k, by) for c, k in PAIRS]
    ops = openings()
    rows = []
    for p in pairs:
        tot = p["m17_stable"] - p["m17_k"]
        for y in list(calc.YEARS) + ["full"]:
            a, b = (p["m17_stable"], p["m17_k"]) if y == "full" else (p["stab"][y], p["k"][y])
            c = tot if y == "full" else p["contrib"][y]
            rows.append([p["cand"], p["kid"], y, it.f9(a), it.f9(b), it.f9(a - b), f"{100 * (a / b - 1):+.4f}", it.f9(c), f"{100 * c / tot:+.2f}"])
    ust = {"pairs": pairs, "openings": ops, "csv": it.csv_text(HEAD, rows), "sverka": [x for p in pairs for x in p["sverka"]]}
    ust["sverka_csv"] = it.csv_text(SV_HEAD, ust["sverka"])
    ust["md"], ust["note11"] = ustoj_text.section(ust), ustoj_text.note11(ust)
    return ust


def bad_rows(ust: dict) -> list:
    return [r for r in ust["sverka"] if r[-1] != "ok"]
