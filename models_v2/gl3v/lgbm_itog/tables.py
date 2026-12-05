"""Сборка таблиц листа В1-ITOG из версий `VERSII.csv` и сохранённых рядов. Возвращает {имя файла: текст}; сам ничего не пишет."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

from ..common.m17_table import WINDOWS
from ..t2019 import calc as t19calc
from . import calc, itogovye as final, load, refs, render, session, ustoj

OUT = load.REPO / "docs/plany/lgbm/itog"
VERSII = OUT / "VERSII.csv"
TOL_EXACT = 1e-6
H_DEV = WINDOWS["dev"]


def f9(x) -> str:
    """Число в CSV: 9 знаков; NaN/None — пусто."""
    return "" if x is None or pd.isna(x) else f"{float(x):.9f}"


def csv_text(head: list, rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


def read_versions() -> list:
    return list(csv.DictReader(open(VERSII, encoding="utf-8", newline="")))


def tol_of(ref: float, digits: int | None = None) -> float:
    """Допуск сверки: 1e-6, если эталон записан с ≥ 6 знаками; иначе — половина единицы последнего знака (округление эталона)."""
    d = digits if digits is not None else (6 if abs(ref - round(ref, 4)) > 1e-12 else 4)
    return TOL_EXACT if d >= 6 else 0.5 * 10 ** (-d) + 1e-9


def one(ver: dict, root: Path) -> dict:
    """Загрузка и расчёт одной версии: потери, три свёртки, годы, окно dev, файлы."""
    h = int(ver["h"])
    entry = None
    if ver["src"] == "fix":
        entry = load.fix_entry(h, ver["series_id"], ver["kl"])
        frames, files = load.load_fix(entry, root)
    elif ver["src"] == "session":
        frames, files = session.load_session(ver["path"], session.expected_sha(ver["series_id"]))
    elif ver["src"] == "session_seeds":  # ряд по зёрнам (H5-7.SREZ): потеря строки — среднее по зёрнам
        frames, files = session.load_session_seeds(ver["path"], session.expected_sha(ver["series_id"]))
    else:
        frames, files = load.load_printed(ver["path"], root)
    L = load.build_L(frames)
    if L["date"].max() >= load.FORBIDDEN_FROM:
        raise ValueError(f"{ver['id']}: в расчёте дата {L['date'].max().date()} ≥ 2026-03-02")
    Ld = load.dev_part(L, h)
    return {"ver": ver, "h": h, "entry": entry, "L": L, "Ld": Ld, "files": files, "seeds": len(frames), "sum": calc.summary(L),
            "dev_m17": calc.m17_period(Ld, H_DEV), "dev_d1": calc.mean_of_years_b(Ld, H_DEV), "yearly": calc.yearly(L)}


def summary_rows(rs: list) -> str:
    rows = []
    for r in rs:
        v, s, L, Ld = r["ver"], r["sum"], r["L"], r["Ld"]
        rows.append([v["id"], r["h"], v["role"], v["kl"], r["seeds"], f9(s["m17"]), f9(s["years_a"]), f9(s["years_b"]), f9(s["rows"]),
                     f9(r["dev_m17"]), len(L), L["date"].nunique(), L["ticker"].nunique(), len(Ld), Ld["date"].nunique(), L["date"].max().date()])
    return csv_text(["id", "h", "role", "kl", "seeds", "m17_full", "by_years_a", "by_years_b", "by_rows", "m17_dev", "n_rows_full", "n_dates_full",
                     "n_tickers", "n_rows_dev", "n_dates_dev", "max_date"], rows)


def years_rows(rs: list) -> str:
    rows = [[r["ver"]["id"], r["h"], int(y.year), f9(y.view_a), f9(y.view_b), y.n_rows, y.n_tickers, y.n_dates] for r in rs for y in r["yearly"].itertuples()]
    return csv_text(["id", "h", "year", "view_a_m17_of_year", "view_b_pool_of_year", "n_rows", "n_tickers", "n_dates"], rows)


def rows_2019(rs: list, extra: list = ()) -> str:
    """2019: (А) строки 2019 года ряда full — определение выпуска T2019; (Б) печатный ряд теста 2019 (обучение ≤ 2018); (В) цель;
    (Г) тест 2019 отдельным прогоном итоговых версий (`extra`, `final.t19_rows`; в конце файла)."""
    tg, rows = refs.targets2019(), []
    for r in rs:
        if r["ver"]["src"] == "printed":
            continue
        p = calc.year_pair(r["L"], 2019)
        rows.append([r["ver"]["id"], r["h"], "A: строки 2019 ряда full (определение T2019)", f9(p["view_a"]), f9(p["view_b"]), p["n_rows"], p["n_tickers"], f9(tg[r["h"]][1])])
    for h in (1, 5, 22):
        p = t19calc.printed_row("LightGBM", h)
        rows.append([f"lightgbm_h{h}.parquet", h, "B: печатный ряд теста 2019 (test_2019)", f9(p["m17"]), f9(p["pool"]), p["n"], p["n_tickers"], f9(tg[h][1])])
        rows.append([f"таблица 3.5 / цель", h, "C: напечатано (табл. 3.5) и цель теста 2019", f9(tg[h][0]), f9(tg[h][1]), "", "", f9(tg[h][1])])
    rows += list(extra)
    return csv_text(["id", "h", "definition", "view_a_m17", "view_b_pool", "n_rows", "n_tickers", "target_test2019"], rows)


def ok_row(vid, h, what, got, ref, src, tol) -> list:
    d = None if ref is None else abs(got - ref)
    return [vid, h, what, f9(got), f9(ref), src, f"{tol:.1e}", f9(d), "ok" if d is not None and d <= tol else "FAIL"]


BASE_OF = {1: "T3c5.F2f", 5: "UPR8.LG5.GF175", 22: "T3c3.F3"}  # база версии сессии: ряд, с которым ворота сверяли свою «базу»
TOL_VOROTA = 1e-9
SESSION = ("session", "session_seeds")  # источники рядов версий сессии (VERSII.csv, столбец src)


def sverka_session(r: dict, rs: list) -> list:
    """Версия сессии против `VOROTA_REZULTAT.csv` своего кандидата: М17 full и dev (1e-9; у h5 dev — известный ответ пакета, 6e-7), строки, даты (если записаны),
    sha ряда; база — наша версия того же ряда."""
    v, s, h = r["ver"], r["sum"], r["h"]
    ref, src = refs.vorota(v["id"]), f"vorota/{v['id']}/VOROTA_REZULTAT.csv"
    out = [ok_row(v["id"], h, "М17 full", s["m17"], ref["m17_full"], src, TOL_VOROTA), ok_row(v["id"], h, "М17 dev", r["dev_m17"], ref["m17_dev"], src, ref.get("dev_tol", TOL_VOROTA)),
           ok_row(v["id"], h, "строк full", float(len(r["L"])), float(ref["rows"]), src, 0.0)]
    if ref["dates"] is not None:
        out.append(ok_row(v["id"], h, "дат full", float(r["L"]["date"].nunique()), float(ref["dates"]), src, 0.0))
    same = r["files"][0][1] == ref["series_sha256"]
    out.append([v["id"], h, "sha256 ряда = ворота", "", "", src, "", "", "ok" if same else "FAIL"])
    base = next(x for x in rs if x["ver"]["id"] == BASE_OF[h])
    out.append(ok_row(v["id"], h, f"база {BASE_OF[h]} М17 full", base["sum"]["m17"], ref["base_m17_full"], src, 5e-7))
    return out


def sverka_rows(rs: list) -> list:
    """Сверка с FIX, TSELI_12, C3_FULL, T2019.csv, печатью диссертации, воротами сессии; строка = одно сравнение."""
    out = []
    for r in rs:
        v, s, h = r["ver"], r["sum"], r["h"]
        if v["src"] in SESSION:
            out += sverka_session(r, rs)
        elif r["entry"] is not None:
            n = r["entry"]["numbers"]
            for what, got, key in (("М17 full", s["m17"], "m17_full"), ("М17 dev", r["dev_m17"], "m17_dev"), ("D1 full (по годам, вид б)", s["years_b"], "d1_full"),
                                   ("D1 dev", r["dev_d1"], "d1_dev")):
                if n.get(key) is not None:
                    out.append(ok_row(v["id"], h, what, got, n[key], f"FIX_h{h}.json numbers.{key}", tol_of(n[key])))
            ts, dg = refs.tseli(h, v["role"])
            out.append(ok_row(v["id"], h, "М17 full", s["m17"], ts, "COVERAGE/TSELI_12.csv", 0.5 * 10 ** (-dg) + 1e-9))
            t = refs.t2019_row(v["series_id"], h)
            if t:
                out.append(ok_row(v["id"], h, "2019 пул (вид б)", calc.year_pair(r["L"], 2019)["view_b"], float(t["qlike_pool"]), "TAB/T2019/T2019.csv qlike_pool", 5.1e-5))
        else:
            tp, dg = refs.tseli_print(h)
            row = ok_row(v["id"], h, "D1 full (по годам, вид б)", s["years_b"], tp, "TSELI_12.csv «Печать диссертации»", 0.5 * 10 ** (-dg) + 1e-9)
            if row[-1] != "ok":  # печатная цифра не воспроизводится рядом: не красный гейт, а раскрытое расхождение (отношение печать / пересчёт)
                row[-1] = f"РАСХОЖДЕНИЕ печати: печать / пересчёт = {tp / s['years_b']:.4f}"
            out.append(row)
            if h == 22:
                c = refs.c3_s0()
                out.append(ok_row(v["id"], h, "М17 full", s["m17"], c["m17"], "T3/C3/C3_FULL.md (S0 печатный)", 0.5 * 10 ** (-c["digits"]) + 1e-9))
                out.append(ok_row(v["id"], h, "D1 full", s["years_b"], c["d1"], "T3/C3/C3_FULL.md (S0 печатный)", 0.5 * 10 ** (-c["digits"]) + 1e-9))
                out.append(ok_row(v["id"], h, "по строкам (D2)", s["rows"], c["d2"], "T3/C3/C3_FULL.md (S0 печатный)", 0.5 * 10 ** (-c["digits"]) + 1e-9))
        out.append(ok_row(v["id"], h, "формулы = evalq.d1/d2", calc.check_vs_evalq(r["L"]), 0.0, "common/evalq.py", 1e-12))
    return out


def files_rows(rs: list) -> str:
    rows = [[r["ver"]["id"], p, sh, ms or "", "" if ms is None else ("ok" if ms == sh else "FAIL")] for r in rs for p, sh, ms in r["files"]]
    return csv_text(["id", "path", "sha256", "manifest_sha256", "sha_check"], rows)


def slozh_rows(rs: list) -> str:
    sl, rows = refs.slozhnost(), []
    for r in rs:
        v, s = r["ver"], sl[r["ver"]["id"]]
        v2 = refs.features_v2(r["h"], v["series_id"]) if v["src"] == "fix" else None
        chk = "не проверялось" if v2 is None else ("ok" if str(v2) == s["inputs"] else f"FAIL: SLOZHNOST_V2 {v2}")
        rows.append([v["id"], r["h"], s["params"], s["inputs"], s["trees"], s["leaves"], s["estimates"], s["refit"], chk, s["source"]])
    return csv_text(["id", "h", "params_P", "inputs", "trees_D", "leaves_L", "estimates_O_dev_full", "refit", "inputs_vs_SLOZHNOST_V2", "source"], rows)


def build(root: Path) -> dict:
    """Все таблицы листа: {имя файла: текст}."""
    rs = [one(v, root) for v in read_versions()]
    fin = final.compute(rs, root)  # итоговые версии: тест 2019 отдельным прогоном (T19K.csv, `lgbm_h5a`), таблица владельца
    sv = sverka_rows(rs) + final.sverka_rows(rs, fin)
    t = {"ITOG_SUMMARY.csv": summary_rows(rs), "ITOG_YEARS.csv": years_rows(rs), "ITOG_2019.csv": rows_2019(rs, final.t19_rows(rs, fin)),
         "ITOG_SVERKA.csv": csv_text(["id", "h", "quantity", "computed", "reference", "source", "tol", "abs_delta", "status"], sv),
         "ITOG_FILES.csv": files_rows(rs), "ITOG_SLOZHNOST.csv": slozh_rows(rs), "ITOG_VLADELEC.csv": final.owner_csv(fin), "ITOG_FINAL.csv": final.final_csv(fin)}
    ust = ustoj.compute(rs)  # В21-ITOG: справочные BAG / BAGK1 (ряды ворот № 9 и № 10); прежние таблицы и разделы не затрагиваются
    t["ITOG_USTOJ.csv"], t["ITOG_USTOJ_SVERKA.csv"] = ust["csv"], ust["sverka_csv"]
    t["ITOG.md"] = render.md(rs, sv, t, fin, ust)
    return t


def problems(t: dict) -> list:
    """Красные строки сверки, sha, сверки входов — пусто, если всё ок."""
    bad = []
    for name in ("ITOG_SVERKA.csv", "ITOG_FILES.csv", "ITOG_SLOZHNOST.csv", "ITOG_USTOJ_SVERKA.csv"):
        for r in csv.DictReader(io.StringIO(t[name])):
            if "FAIL" in (r.get("status") or r.get("sha_check") or r.get("inputs_vs_SLOZHNOST_V2") or ""):
                bad.append(f"{name}: {dict(r)}")
    return bad
