"""Тексты выходов сравнения: csv (разделитель «;», десятичная запятая — как svodka/*.csv) и SRAVNENIE.md. Метка времени в файлы не пишется (сверка `--check`)."""
from __future__ import annotations

import math

from . import sravn_core as C

LABEL = {"dev": "dev (цель ≤ 31.12.2021)", "full": "full (строгое)", "2019": "2019 (год даты прогноза; HAR-J — строки общего ряда full, не отдельный прогон)", "full_bez2022": "full без 2022",
         "full_bez_zamen": "full без замен фильтром HAR-J (repl)"}
NOTE_2019 = "HAR-J: строки 2019 года общего ряда full; ряда отдельного прогона теста 2019 в ветке нет"
NOTE_2019_CSV = NOTE_2019.replace("; ", ", ")  # в csv разделитель «;»
MODEL_X, MODEL_O = "XGBoost по тикерам", "общая модель XGBoost"


def f(v, nd: int = 6) -> str:
    """Число с десятичной запятой; nan / None — пусто."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.{nd}f}".replace(".", ",")


def fp(v) -> str:
    """p-значение: 4 значащие цифры, запятая."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.4g}".replace(".", ",")


def csv_text(head: list, rows: list) -> str:
    return "\n".join([";".join(head)] + [";".join(str(c) for c in r) for r in rows]) + "\n"


def sravn_rows(res: dict, holm: dict, ver: dict) -> list:
    """Строки SRAVNENIE: по h и окнам; Холм (три горизонта, окно full) — только в строке full."""
    out = []
    for h in sorted(res):
        for w in C.WINDOWS:
            r = res[h]["windows"][w]
            ph = fp(holm[h]) if w == "full" else ""
            out.append([ver[h], h, w, r["n_rows"], r["n_dates"], f(r["m17_x"]), f(r["m17_h"]), f(r["razn"]), f(r["otnoshenie_pct"], 2), f(r["otnoshenie_pct"] - 100.0, 2),
                        r["lag"], f(r["dm"], 3), fp(r["p_two"]), ph, f"{r['n_luchshe']} из {r['n_tickers']}", fp(r["p_two_proekt"]), NOTE_2019_CSV if w == "2019" else ""])
    return out


SRAVN_HEAD = ["versiya", "h", "okno", "strok", "dat", "M17_XGBoost", "M17_HARJ", "raznost", "otnoshenie_pct", "otkl_pct", "lag_NW", "DM", "p_dvuhstor",
              "p_Holm_3gor_full", "bumag_XGBoost_luchshe", "p_dvuhstor_test_proekta", "primechanie"]


def po_bumagam(res: dict) -> str:
    rows = []
    for h in sorted(res):
        t = res[h]["by_ticker"]
        for tk in t.index:
            rows.append([h, tk, f(t.loc[tk, "full_x"]), f(t.loc[tk, "full_h"]), f(t.loc[tk, "full_x"] - t.loc[tk, "full_h"]),
                         f(t.loc[tk, "2019_x"]), f(t.loc[tk, "2019_h"]), f(t.loc[tk, "2019_x"] - t.loc[tk, "2019_h"])])
    return csv_text(["h", "tiker", "qlike_XGBoost_full", "qlike_HARJ_full", "raznost_full", "qlike_XGBoost_2019", "qlike_HARJ_2019", "raznost_2019"], rows)


def po_godam(res: dict) -> str:
    rows = []
    for h in sorted(res):
        for _, r in res[h]["by_year"].iterrows():
            rows.append([h, int(r["god"]), int(r["n_rows"]), int(r["n_tickers"]), f(r["m17_x"]), f(r["m17_h"]), f(r["razn"])])
    return csv_text(["h", "god", "strok", "bumag", "M17_XGBoost", "M17_HARJ", "raznost"], rows)


def stroki(acc: dict, facts: dict) -> str:
    """Учёт строк: по горизонту и стороне; число общих, наибольшее расхождение факта RV."""
    rows = []
    for key in sorted(acc):
        for h in sorted(acc[key]):
            a, fa = acc[key][h], facts[key][h]
            for side, name in (("x", MODEL_X if key == "xgb" else MODEL_O), ("h", "HAR-J")):
                s = a[side]
                rows.append([name, h, s["n_file"], s["data_vne"], s["cel_posle_2025"], s["cel_neizvestna"], s["rv_ne_polozh"], s["ostalos"], s["bez_pary"], a["n_pair"],
                             f"{fa['max_rel']:.3e}".replace(".", ","), "" if fa["n_tp_mismatch"] is None else fa["n_tp_mismatch"]])
    return csv_text(["ryad", "h", "strok_v_fajle", "data_vne_2017_2025", "cel_posle_31_12_2025", "cel_neizvestna", "rv_ne_polozhitelen", "ostalos", "bez_pary", "obshchih_strok",
                     "max_otn_raschozhdenie_rv", "tdate_ne_ravna_tp"], rows)


def check_csv(rows: list) -> str:
    return csv_text(["proverka", "poluchili", "ozhidali", "dopusk", "status", "primechanie"],
                    [[r["proverka"], f(r["poluchili"]), f(r["ozhidali"]), "" if r["dopusk"] is None else f"{r['dopusk']:g}".replace(".", ","), r["status"], r["primechanie"]] for r in rows])


def md_table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def md_block(res: dict, holm: dict, title: str) -> str:
    head = ["h", "окно", "строк", "М17 XGBoost", "М17 HAR-J", "разность", "отношение, %", "p DM (двуст.)", "бумаг лучше", "p Холма (full, 3 гор.)"]
    rows = []
    for h in sorted(res):
        for w in C.WINDOWS:
            r = res[h]["windows"][w]
            rows.append([h, LABEL[w], r["n_rows"], f(r["m17_x"], 4), f(r["m17_h"], 4), f(r["razn"], 4), f(r["otnoshenie_pct"], 1), fp(r["p_two"]),
                         f"{r['n_luchshe']} из {r['n_tickers']}", fp(holm[h]) if w == "full" else ""])
    return f"### {title}\n\n" + md_table(head, rows)
