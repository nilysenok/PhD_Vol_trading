"""Сравнение «XGBoost по тикерам» с базовой HAR-J проекта `K11.Jl15` на трёх горизонтах (17 бумаг, QLIKE; лист Т-сравнение).

  python3 -m models_v2.gl3v.xgbtik.sravn_run --write     (самопроверка входов, расчёт, запись в docs/plany/xgb/tik/sravn_harj/)
  python3 -m models_v2.gl3v.xgbtik.sravn_run --check     (то же без записи: сверка с файлами; расхождение — код 1)

Версия XGBoost — h1 из svodka/VYBOR.csv (картина А), h5 и h22 из krug_7/VYBOR.csv (пара должна быть открыта на full и 2019 в POPYTKI.csv); справочно — общая модель (I120 / XL6·К1 / L6).
Расчёт — `sravn_core`, чтение — `sravn_data`, самопроверка — `sravn_proverka`, тексты — `sravn_md`. Прогнозы с датой цели после 31.12.2025 в метрики не входят.
"""
from __future__ import annotations

import argparse
import sys

from . import sravn_core as C, sravn_data as D, sravn_md as T, sravn_proverka as P, sravn_t2019 as Q
from .consts import DOC, HORIZONS

OUT = DOC / "sravn_harj"
HEAD_MD = """# Сравнение XGBoost по тикерам с базовой HAR-J проекта

Статус: разработка (окна dev, full 2017–2025, 2019 по году даты прогноза); данные ≥ 2026 и отложенная выборка не читались. Единая потеря — QLIKE (r − ln r − 1, r = rv/f);
М17 = среднее по 17 бумагам среднего дневного QLIKE бумаги. Разность = М17 XGBoost − М17 HAR-J: **отрицательная — XGBoost лучше**; отношение = М17 XGBoost / М17 HAR-J, в %.

- XGBoost: {versions}; ряд формы собирается функциями сводки (`otchet_metrika.read_rows`, `ocenka.form_frames`), пара открыта на full и 2019 (POPYTKI.csv).
- HAR-J: `K11.Jl15` (базовая, решение владельца 04.12.2026), ветка gl3-v-harj, `docs/plany/harj/ITOG2/ryady/`; sha256 файлов сверен.
- Общие строки: объединение по (бумага, **дата прогноза**, h); окно строгое — дата прогноза 2017–2025, дата цели не позже 31.12.2025, rv > 0; окно 2019 — по году даты прогноза.
- Тест Диболда–Мариано: ряд d_t — среднее по бумагам даты t от (потеря XGBoost − потеря HAR-J); DM = d̄ / √(LRV/T); LRV — Ньюи–Уэст, ядро Бартлетта,
  γ_k = (1/T)Σ(d_t − d̄)(d_{{t−k}} − d̄), лаг L = max(5, h − 1); двусторонний p по N(0,1), без поправки Харви–Лейборна–Ньюболда. Справочно в csv — p теста проекта (лаг h − 1 + ⌈4(T/100)^(2/9)⌉, HLN, t(T − 1)).
  Знак: DM > 0 — XGBoost хуже. Поправка Холма — на три горизонта, окно full (m = 3).
- Общая модель (справочно): потеря строки — среднее потерь трёх зёрен (`xgbfix.spec_calc.own_L`, строки rv ≤ 0 удалены при чтении); дата цели берётся из ряда HAR-J по ключу (бумага, дата прогноза).
- Строки h-дневных прогнозов перекрываются; p DM — по дневному ряду с поправкой на автокорреляцию, при коротких окнах (2019: около 250 дат) лаг велик относительно ряда.
"""


def build(log=print) -> tuple:
    """({имя файла: текст}, строки самопроверки). Отказ (Refusal) — ничего не записано."""
    ver = {h: "{} · {}".format(*D.version(h)) for h in HORIZONS}
    res = {"xgb": {}, "obsh": {}}
    acc = {"xgb": {}, "obsh": {}}
    facts = {"xgb": {}, "obsh": {}}
    checks, t19 = [], D.load_t2019()
    for h in HORIZONS:
        hj, x = D.load_harj(h), D.load_xgb(h)
        xo = D.load_obshchaya(h, hj)
        checks += P.harj_rows(h, hj, t19) + P.xgb_rows(h, x, C.merge_pair(x, hj)) + P.obshchaya_rows(h, xo)
        for key, ser in (("xgb", x), ("obsh", xo)):
            r = C.compare(ser, hj, h)
            res[key][h], acc[key][h], facts[key][h] = r, r["accounting"], r["facts"]
            log(f"h{h} {key}: общих строк {r['facts']['n_common']}, max отн. расхождение rv {r['facts']['max_rel']:.2e}")
    bad = [c for c in checks if c["status"] == "РАСХОЖДЕНИЕ"]
    if bad:
        raise C.Refusal("самопроверка: " + "; ".join(c["proverka"] for c in bad))
    holm = {k: dict(zip(HORIZONS, C.holm_family([res[k][h]["windows"]["full"]["p_two"] for h in HORIZONS]))) for k in res}
    ver_o = {1: "I120", 5: "XL6·К1", 22: "L6"}
    files = {"SRAVNENIE.csv": T.csv_text(T.SRAVN_HEAD, T.sravn_rows(res["xgb"], holm["xgb"], ver)),
             "SRAVNENIE_OBSHCHAYA.csv": T.csv_text(T.SRAVN_HEAD, T.sravn_rows(res["obsh"], holm["obsh"], ver_o)),
             "PO_BUMAGAM.csv": T.po_bumagam(res["xgb"]), "PO_GODAM.csv": T.po_godam(res["xgb"]),
             "STROKI.csv": T.stroki(acc, facts), "PROVERKA_VHODOV.csv": T.check_csv(checks)}
    lv = Q.level_rows(res["xgb"], t19)
    files["T2019_OTDELNYJ.csv"], files["T2019_OTDELNYJ_PO_BUMAGAM.csv"] = Q.levels_csv(lv), Q.tickers_csv(res["xgb"], t19)
    files["SRAVNENIE.md"] = md(res, holm, ver, checks, Q.md_section(lv, res["xgb"], t19))
    return files, checks


def md(res: dict, holm: dict, ver: dict, checks: list, t19_md: str) -> str:
    head = HEAD_MD.format(versions="; ".join(f"h{h}: {ver[h]}" for h in HORIZONS))
    ck = T.md_table(["проверка", "получили", "ожидали", "статус"], [[c["proverka"], T.f(c["poluchili"]), T.f(c["ozhidali"]), c["status"]] for c in checks])
    parts = [head, T.md_block(res["xgb"], holm["xgb"], "XGBoost по тикерам против HAR-J K11.Jl15"),
             "Строки «без замен» — общие строки без тех, где прогноз HAR-J заменён фильтром (`repl`). Таблицы по бумагам и годам — `PO_BUMAGAM.csv`, `PO_GODAM.csv`; учёт строк — `STROKI.csv`.",
             t19_md,
             T.md_block(res["obsh"], holm["obsh"], "Справочно: общая модель XGBoost (I120 на h1, XL6·К1 на h5, L6 на h22) против HAR-J K11.Jl15"),
             "### Самопроверка входов\n\n" + ck + "\n\nТест 2019 HAR-J «по определению диссертации» (отдельный прогон): воспроизведён из сводного csv (среднее по 17 бумагам); ряда по дням нет. " + T.NOTE_2019 + "."]
    return "\n\n".join(parts) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        files, checks = build()
    except C.Refusal as e:
        print(f"ОТКАЗ: {e}")
        return 2
    for c in checks:
        print(f"{c['status']:18s} {c['proverka']}")
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (OUT / name).write_text(text, encoding="utf-8")
        print(f"записано {len(files)} файлов в {OUT}")
        return 0
    diff = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != t]
    print("сверка: файлы совпали" if not diff else f"сверка: расходятся {diff}")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
