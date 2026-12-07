"""Лист ИТ-Л4: независимая сверка чисел описания с файлами-источниками. `numbers(text, src)` НЕ пользуется сборщиком (`st40_text`, `st40_res`, `st40_cav`): csv читаются заново, числа форматируются здесь же;
возвращает список «чего в тексте не нашлось». Пустой список — каждое проверенное число источника стоит в тексте так, как записано в источнике. Число, вписанное руками и расходящееся с источником, попадает в список (тест-мутант)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .consts import ANCHORS, HORIZONS
from .st40_src import Src


def raw(path: Path, delim: str = ";") -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=delim))


def c4(x: str) -> str:
    return f"{float(str(x).replace(',', '.')):.4f}".replace(".", ",")


def c6(x: str) -> str:
    return f"{float(str(x).replace(',', '.')):.6f}".replace(".", ",")


def sg1(x: str) -> str:
    return f"{float(x):+.1f}".replace(".", ",")


def pv(x: str) -> str:
    return "<0,0001" if float(x) < 1e-4 else c4(x)


def numbers(text: str, src: Src) -> list:
    miss = []

    def need(label: str, s: str) -> None:
        if s not in text:
            miss.append(f"{label}: {s!r}")

    def need_row(label: str, *cells: str) -> None:
        """Ячейки одной строки таблицы подряд (через пробелы): число, стоящее в другой таблице, строку не заменит."""
        if not re.search(r"\s+".join(re.escape(c) for c in cells), text):
            miss.append(f"{label}: {' '.join(cells)!r}")

    vyb = {int(r["h"]): r for r in raw(src.path("vybor"))}
    goal = {(r["id"], int(r["h"])): float(r["value"]) for r in raw(src.path("celi"), ",") if r["id"] in ("full", "test2019", "full_plus")}
    for h, r in vyb.items():
        need_row(f"VYBOR h{h} строка таблицы 5.2", f"h{h}", r["forma"], r["M17_full_A"], r["M17_full_B"], r["M17_2019"], r["M17_dev"])
        need(f"VYBOR h{h} ступень", r["stupen"])
        for gid, lab, col in (("full", "full", "M17_full_A"), ("full_plus", "full+", "M17_full_A"), ("test2019", "тест 2019", "M17_2019")):
            if (gid, h) in goal:
                fact = float(r[col].replace(",", "."))
                need_row(f"цели h{h} {gid}", f"h{h} {lab}", f"{goal[(gid, h)]:.3f}".replace(".", ","), r[col], f"{(goal[(gid, h)] - fact) / goal[(gid, h)] * 100:.2f}".replace(".", ","))
    f19 = float(vyb[1]["M17_2019"].replace(",", "."))
    need("запас h1 тест 2019", f"Запас по тесту 2019 на h1 — {(goal[('test2019', 1)] - f19) / goal[('test2019', 1)] * 100:.2f}".replace(".", ",") + " %")
    ids = [int(r["popytka"]) for r in raw(src.path("popytki"))]
    need("число пар", f"Выбор среди {len(ids)} открытых пар")
    for r in raw(src.path("sravn")):
        h, o = r["h"], r["okno"]
        for col in ("m17_versiya", "m17_k14"):
            need(f"SRAVNENIE h{h} {o} {col}", c4(r[col]))
        need(f"SRAVNENIE h{h} {o} p_nw", pv(r["p_nw"]))
        need(f"SRAVNENIE h{h} {o} p_proekt", pv(r["p_proekt"]))
        need(f"SRAVNENIE h{h} {o} разн", sg1(r["razn_pct"]))
    for r in raw(src.path("vklad")):
        if r["tip"] == "uroven" and r["ryad"] in ("K14", "опора", "версия"):
            need(f"VKLAD h{r['h']} {r['ryad']} {r['okno']}", c4(r["m17"]))
    for r in raw(src.path("godam")):
        need(f"PO_GODAM h{r['h']} {r['god']}", sg1(r["versiya_k14_pct"]))
    for r in raw(src.path("period"), ","):
        if r["blok"] == "tsel_versii":
            need(f"PERIOD2 {r['chislo']}", c6(r["versiya_do2025"]))
            need(f"PERIOD2 {r['chislo']}", c6(r["versiya_do0302"]))
    for h in HORIZONS:
        meta = json.loads((src.cells / vyb[h]["stupen"] / f"AFLT_h{h}_{ANCHORS[2]}.json").read_text(encoding="utf-8"))
        for k, v in {**meta["params"], "n_estimators": meta["n_estimators"]}.items():
            need(f"ячейка h{h} {k}", f"{k} = {v:g}".replace(".", ","))
    return miss
