"""Лист Л15 (X-025): таблица «опора без деревьев / итоговая версия / базовая HAR-J» на full и тесте 2019 по трём горизонтам.

  python3 -W ignore -m models_v2.gl3v.xgbtik.st24_opora --write    # docs/plany/xgb/tik/gl3/OPORA_VERSIYA_HARJ.{md,csv}
  python3 -W ignore -m models_v2.gl3v.xgbtik.st24_opora --check    # пересобирает в памяти, сверяет побайтно; код 1 при расхождении

Строки: опора без деревьев — справка `T18gp_0` в форме версии горизонта; итоговая версия — `sravn_data.version(h)`; базовая HAR-J К11.Jl15 (full — строгое окно ряда, 2019 — отдельный
прогон `ITOG2_T2019.csv`); h22 — строка сравнения `T19u25 · T2a`. Числа XGBoost — М17 `otchet_metrika.pair_metrics`. Читаются только пары, уже открытые в POPYTKI.csv; новых не открывает,
счётчик просмотров не пишет (читает прогнозы функциями `read_rows`, `pair_metrics`).
"""
from __future__ import annotations

import argparse
import sys

from . import sravn_core as C, sravn_data as D, st24_md as T
from .consts import CELLS, DOC

OPORA = "T18gp_0"
SRAVN = ("T19u25", "T2a")  # h22: пара «по правилу X-021» (строка сравнения)
SRAVN_H = 22
OUT = DOC / "gl3"
CSV_FILE, MD_FILE = OUT / "OPORA_VERSIYA_HARJ.csv", OUT / "OPORA_VERSIYA_HARJ.md"
STUPENI = DOC / "krug_7" / "STUPENI.csv"


def xgb_pair(stupen: str, forma: str, h: int, root=CELLS) -> tuple:
    """(М17 full, М17 2019) пары: прогнозы ячеек ступени, окна и М17 — как в STUPENI.csv (`otchet_metrika.pair_metrics`)."""
    from . import otchet_metrika as M
    D.register_all()
    rows = M.read_rows(stupen, h, root)
    if rows is None:
        raise C.Refusal(f"{stupen} h{h}: ячейки не готовы")
    m = M.pair_metrics(rows, (forma,))[forma]
    return m["full"], m["t19"]


def harj_full(hj) -> float:
    """М17 full ряда HAR-J: строгое окно (даты прогноза 2017–2025, цель ≤ 31.12.2025, rv > 0), среднее по 17 бумагам среднего дневного QLIKE бумаги."""
    S = hj.rename(columns={"rv": "rv_h", "loss": "lh"})
    return C.m17(S[C.mask(S, "full")].groupby("ticker")["lh"].mean())


def harj_t19(t19: dict, h: int) -> float:
    """М17 2019 HAR-J — отдельный прогон теста (среднее 17 бумаг файла `ITOG2_T2019.csv`), не окно общего ряда."""
    return sum(t19[h].values()) / len(t19[h])


def row(kind: str, h: int, pair: tuple, full: float, t19: float) -> dict:
    return {"h": h, "kind": kind, "stupen": pair[0], "forma": pair[1], "full": float(full), "t19": float(t19)}


def build_rows(version=D.version, opened=D.check_opened, xgb=xgb_pair, harj=D.load_harj, t2019=D.load_t2019) -> list:
    """Строки таблицы; неоткрытая пара — Refusal до чтения прогнозов (новых пар не открываем)."""
    t19, out = t2019(), []
    for h in T.HS:
        ver = version(h)
        pairs = [("opora", (OPORA, ver[1])), ("versiya", ver)] + ([("sravn", SRAVN)] if h == SRAVN_H else [])
        for kind, pair in pairs:
            opened(*pair)
            out.append(row(kind, h, pair, *xgb(*pair, h)))
        out.append(row("harj", h, ("", ""), harj_full(harj(h)), harj_t19(t19, h)))
    return out


def cross_check(rows: list, stupeni=STUPENI, vybor=D.VYBOR) -> list:
    """Числа XGBoost против STUPENI.csv (h5, h22) и svodka/VYBOR.csv (h1, картина А): до четырёх знаков; расхождение — Refusal. Возвращает строки «источник: сверено»."""
    ref = {(r["stupen"], r["forma"], int(r["h"])): (r["M17_full"], r["M17_2019"]) for r in D._table(stupeni)}
    ref.update({(r["stupen"], r["forma"], int(r["h"])): (r["M17_full"], r["M17_2019"]) for r in D._table(vybor) if r["kartina"] == D.KARTINA})
    done = []
    for r in rows:
        if r["kind"] == "harj":
            continue
        key = (r["stupen"], r["forma"], r["h"])
        if key not in ref:
            continue
        if (T.f4(r["full"]), T.f4(r["t19"])) != ref[key]:
            raise C.Refusal(f"{key}: таблица {T.f4(r['full'])}/{T.f4(r['t19'])}, источник {ref[key][0]}/{ref[key][1]}")
        done.append(key)
    return done


def status(rows: list) -> tuple:
    n = len(D._table(D.POPYTKI))
    st = (f"Статус: тест 2019–2025, потолок: выбор среди {n} открытых пар. Версии по горизонтам — `sravn_data.version(h)` (h1 — svodka/VYBOR.csv, картина А; "
          "h5 и h22 — krug_7/VYBOR.csv); опора без деревьев — справка `T18gp_0` в форме версии; строка сравнения — пара по правилу X-021. М17 QLIKE, меньше — лучше.")
    src = ("Источник: XGBoost — прогнозы ячеек ступеней, `otchet_metrika.pair_metrics` (full — даты прогноза 2017–2025, цель ≤ 31.12.2025; 2019 — год даты прогноза); сверено с "
           "`krug_7/STUPENI.csv` и `svodka/VYBOR.csv`. HAR-J К11.Jl15: full — ряд `sravn_data.load_harj` (sha256 " + ", ".join(f"h{h} {D.HARJ_SHA[h][:12]}" for h in T.HS)
           + f"), строгое окно; 2019 — отдельный прогон `{D.T2019_FILE}` (sha256 {D.T2019_SHA[:12]}), а не окно общего ряда.")
    return st, src


def files(rows=None) -> dict:
    rows = rows or build_rows()
    cross_check(rows)
    st, src = status(rows)
    return {CSV_FILE: T.csv_text(rows), MD_FILE: T.md_text(rows, st, src)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    fs = files()
    if a.write:
        for p, t in fs.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(t, encoding="utf-8")
        print(f"записано {len(fs)} файла")
        return 0
    bad = [p.name for p, t in fs.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
    print(("расхождение: " + ", ".join(bad)) if bad else f"файлы совпали ({len(fs)})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
